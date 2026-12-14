"""训练独立 MEE，并评估给定标注规则时的 C.R. 关联指标。"""

import argparse
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .mee import ModularMEE
from .mee_data import MEEDataset
from .vle import HEADS, WIDTH


def association_metrics(scores, targets, threshold):
    predicted = scores >= threshold
    positive = targets.bool()
    tp = (predicted & positive).sum().item()
    fp = (predicted & ~positive).sum().item()
    fn = (~predicted & positive).sum().item()
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def select_threshold(scores, targets):
    """仅用验证集选阈值。F1 相同时优先选择精度更高的阈值。"""
    candidates = [(i / 100, association_metrics(scores, targets, i / 100))
                  for i in range(1, 100)]
    return max(candidates, key=lambda item: (item[1]["f1"], item[1]["precision"], item[0]))


def scene_logits(model, sample, device):
    inputs = {name: tensor.to(device) for name, tensor in sample.inputs.items()}
    return model(**inputs), sample.targets.to(device)


def train_epoch(model, samples, order, device, optimizer, batch_size, warmup_lr=None):
    model.train()
    total_loss, count = 0.0, 0
    batches = math.ceil(len(order) / batch_size)
    for batch, start in enumerate(range(0, len(order), batch_size)):
        indices = order[start:start + batch_size]
        batch_count = sum(samples[index].targets.numel() for index in indices)
        if warmup_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = 1e-5 + (warmup_lr - 1e-5) * batch / max(1, batches - 1)
        optimizer.zero_grad(set_to_none=True)
        for index in indices:
            logits, targets = scene_logits(model, samples[index], device)
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"训练样本 {index} 出现非有限 BCE")
            (loss * (targets.numel() / batch_count)).backward()
            total_loss += loss.item() * targets.numel()
            count += targets.numel()
        optimizer.step()
    return total_loss / count


@torch.no_grad()
def evaluate(model, samples, device):
    model.eval()
    logits, labels = [], []
    for sample in samples:
        scene_output, scene_targets = scene_logits(model, sample, device)
        logits.append(scene_output.flatten().cpu())
        labels.append(scene_targets.flatten().cpu())
    logits = torch.cat(logits)
    labels = torch.cat(labels)
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("评估出现非有限 logits")
    return logits.sigmoid(), labels, F.binary_cross_entropy_with_logits(logits, labels).item()


def show_metrics(label, loss, threshold, metrics):
    print(f"{label} | BCE={loss:.6f} | threshold={threshold:.2f} | "
          f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} | "
          f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("mini_associations.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=48, help="每次优化前累计的场景数")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mee_paper_best.pt"))
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("请提供正数 epochs 和 batch-size，以及有限正数 lr")
    checkpoint_path = args.output
    if checkpoint_path.resolve() == args.manifest.resolve():
        parser.error("权重输出路径应与数据清单不同")

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    train = MEEDataset(args.manifest, split="train")
    samples = list(train)
    positives = sum(sample.targets.sum().item() for sample in samples)
    negatives = sum(sample.targets.numel() for sample in samples) - positives
    if not positives or not negatives:
        parser.error("训练数据需要同时包含正例和负例")

    model = ModularMEE(train.rule_vocab_sizes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    print(f"训练场景 {len(samples)}，正例 {int(positives)}，负例 {int(negatives)}，"
          f"width={WIDTH}，lr={args.lr:g}，batch_size={args.batch_size}", flush=True)

    validation = list(MEEDataset(args.manifest, split="val"))
    test = list(MEEDataset(args.manifest, split="test"))
    if not validation or not test:
        parser.error("验证集和测试集都需要至少一个场景")
    order = list(range(len(samples)))
    best_key = (-1.0, -math.inf)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(order)
        warmup = args.lr if epoch == 1 else None
        if epoch > 1:
            optimizer.param_groups[0]["lr"] = args.lr
        train_loss = train_epoch(model, samples, order, device, optimizer, args.batch_size, warmup)
        scores, labels, val_loss = evaluate(model, validation, device)
        threshold, metrics = select_threshold(scores, labels)
        show_metrics(f"Epoch {epoch} 验证，训练 BCE={train_loss:.6f}", val_loss, threshold, metrics)
        key = (metrics["f1"], -val_loss)
        if key > best_key:
            best_key = key
            best_epoch, best_threshold = epoch, threshold
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

    model.load_state_dict(best_state)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": best_state,
        "width": WIDTH,
        "heads": HEADS,
        "paper": True,
        "rule_vocab": train.vocab,
        "threshold": best_threshold,
        "epoch": best_epoch,
    }, checkpoint_path)
    print(f"已保存权重到 {checkpoint_path}", flush=True)
    scores, labels, test_loss = evaluate(model, test, device)
    show_metrics(f"测试 {len(test)} 场景，验证选中 Epoch {best_epoch}", test_loss, best_threshold,
                 association_metrics(scores, labels, best_threshold))


if __name__ == "__main__":
    main()
