"""独立训练 MapDR VLE 的分组阶段或规则理解阶段。"""

import argparse
from collections import Counter
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .vle import BERT_NAME, CATEGORY_FIELDS, RULE_CLASSES, VLEClustering, VLEUnderstanding
from .vle_data import CollateVLE, IGNORE, make_tokenizer, read_examples


DECISION_THRESHOLD = 0.5
LEARNING_RATE = 1e-4
WARMUP_RATE = 1e-5


def pair_metrics(predicted, targets):
    tp = (predicted & targets).sum().item()
    fp = (predicted & ~targets).sum().item()
    fn = (~predicted & targets).sum().item()
    tn = (~predicted & ~targets).sum().item()
    positive_recall = tp / (tp + fn)
    negative_recall = tn / (tn + fp)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / targets.numel(),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "positive_recall": positive_recall, "negative_recall": negative_recall,
        "balanced_accuracy": (positive_recall + negative_recall) / 2,
    }


def cluster_loss(output, targets):
    valid = targets != IGNORE
    scores, labels = output[valid], targets[valid]
    errors = torch.where(labels == 1, 0.7 - scores, scores - 0.3)
    return errors.clamp_min(0).square().mean()


def understanding_loss(output, targets):
    loss = F.binary_cross_entropy_with_logits(output["LaneDirection"], targets["LaneDirection"])
    for field in (*CATEGORY_FIELDS, "text_roles"):
        output_flat = output[field].flatten(0, -2)
        target_flat = targets[field].flatten()
        field_loss = F.cross_entropy(output_flat, target_flat, ignore_index=IGNORE, reduction="sum")
        loss = loss + field_loss / target_flat.ne(IGNORE).sum().clamp_min(1)
    return loss


def to_device(value, device):
    if isinstance(value, dict):
        return {key: tensor.to(device, non_blocking=True) for key, tensor in value.items()}
    return value.to(device, non_blocking=True)


def forward_loss(model, inputs, targets, stage, device, bf16):
    inputs, targets = to_device(inputs, device), to_device(targets, device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        output = model(**inputs)
        loss = cluster_loss(output, targets) if stage == "cluster" else understanding_loss(output, targets)
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"{stage} 阶段出现非有限损失")
    return output, targets, loss


@torch.inference_mode()
def evaluate(model, loader, stage, device, bf16):
    model.eval()
    losses, predictions, labels = [], [], []
    correct, count = Counter(), Counter()
    for inputs, targets in loader:
        output, targets, loss = forward_loss(model, inputs, targets, stage, device, bf16)
        losses.append(loss.item())
        if stage == "cluster":
            valid = targets != IGNORE
            predictions.append((output[valid] >= DECISION_THRESHOLD).cpu())
            labels.append(targets[valid].bool().cpu())
            continue
        for field in (*CATEGORY_FIELDS, "text_roles"):
            valid = targets[field] != IGNORE
            correct[field] += ((output[field].argmax(dim=-1) == targets[field]) & valid).sum().item()
            count[field] += valid.sum().item()
        correct["LaneDirection"] += ((output["LaneDirection"] >= 0) == targets["LaneDirection"].bool()).all(1).sum().item()
        count["LaneDirection"] += targets["LaneDirection"].shape[0]

    if stage == "cluster":
        labels = torch.cat(labels)
        if not labels.any().item() or labels.all().item():
            raise ValueError("分组验证集须同时包含同规则和不同规则的候选对")
        metrics = pair_metrics(torch.cat(predictions), labels)
        criterion = metrics["balanced_accuracy"]
    else:
        metrics = {field: correct[field] / n for field, n in count.items() if n}
        criterion = sum(metrics.values()) / len(metrics)
    return sum(losses) / len(losses), metrics, criterion


def save_checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(value, stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 需要支持 BF16 的 CUDA 设备")
    training, train_uids = read_examples(args.train, "train", args.stage)
    validation, val_uids = read_examples(args.val, "val", args.stage)
    if train_uids & val_uids:
        raise ValueError("训练和验证清单含相同场景")
    tokenizer = make_tokenizer(args.bert)
    classes = {}
    if args.stage == "understand":
        for field, values in RULE_CLASSES.items():
            observed = {example["attributes"][field] for example in training}
            classes[field] = [*values, *sorted(observed.difference(values))]
        model = VLEUnderstanding(len(tokenizer), tokenizer.pad_token_id, classes)
    else:
        model = VLEClustering(len(tokenizer), tokenizer.pad_token_id)
    print(f"阶段 {args.stage}，训练样本 {len(training)}，验证样本 {len(validation)}，初始化 DeiT 和 BERT", flush=True)
    model.vle.initialize_pretrained(args.bert)
    model.to(device)
    loader_options = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(training, shuffle=True, **loader_options,
                              collate_fn=CollateVLE(tokenizer, args.stage, classes, augment=True))
    val_loader = DataLoader(validation, **loader_options,
                            collate_fn=CollateVLE(tokenizer, args.stage, classes, augment=False))
    optimizer = torch.optim.AdamW(model.parameters(), lr=WARMUP_RATE, weight_decay=0.02)
    best = (-float("inf"), -float("inf"))
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, (inputs, targets) in enumerate(train_loader):
            fraction = step / max(1, len(train_loader) - 1) if epoch == 1 else 1.0
            for group in optimizer.param_groups:
                group["lr"] = WARMUP_RATE + fraction * (LEARNING_RATE - WARMUP_RATE)
            optimizer.zero_grad(set_to_none=True)
            _, _, loss = forward_loss(model, inputs, targets, args.stage, device, args.bf16)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val_loss, metrics, score = evaluate(model, val_loader, args.stage, device, args.bf16)
        print(f"Epoch {epoch} | train loss={sum(losses) / len(losses):.6f} val loss={val_loss:.6f} | "
              + " ".join(f"{key}={value:.4f}" for key, value in metrics.items()), flush=True)
        key = (score, -val_loss)
        if key > best:
            save_checkpoint(args.output, {
                "stage": args.stage, "bert": args.bert, "classes": classes,
                "threshold": DECISION_THRESHOLD, "epoch": epoch, "metrics": metrics,
                "model_state_dict": model.state_dict(),
            })
            best = key
            print(f"已保存权重到 {args.output}", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cluster", "understand"))
    parser.add_argument("--train", type=Path, default=root / "vle_batch_train/vle_group_dataset.json")
    parser.add_argument("--val", type=Path, default=root / "vle_batch_val/vle_group_dataset.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bert", default=BERT_NAME, help="BERT-Base 中文模型名或预训练模型本地目录")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.workers < 0:
        parser.error("epochs、batch-size 必须为正数，workers 必须为非负数")
    args.output = args.output or root / f"vle_{args.stage}_best.pt"
    if args.output.resolve() in {args.train.resolve(), args.val.resolve()}:
        parser.error("权重输出路径应与数据清单不同")
    train(args)


if __name__ == "__main__":
    main()
