"""用 MapDR 规则–中心线标签预训练可装入 RuleVLM 的 MEE 编码器。"""

import argparse
from collections import Counter
from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch
from torch import nn
import torch.nn.functional as F
import yaml


ROOT = Path(__file__).resolve().parent
RULE_FIELDS = ("RuleIndex", "LaneType", "AllowedTransport", "EffectiveDate",
               "EffectiveTime", "LowSpeedLimit", "HighSpeedLimit")
ENCODERS = ("vector_encoder", "prompt_encoder")


@dataclass
class Example:
    uid: str
    map_inputs: tuple
    fields: torch.Tensor
    directions: torch.Tensor
    targets: torch.Tensor


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_examples(manifest_path, timestamps, official):
    manifest = read_json(manifest_path)
    root = manifest_path.parent / manifest["dataset_root"]
    scenes = manifest["scenes"]
    if len({scene["uid"] for scene in scenes}) != len(scenes):
        raise ValueError("关联清单含有重复的场景 UID")
    train_attrs = [row["attr_info"] for scene in scenes if scene["split"] == "train" for row in scene["rules"]]
    vocab = {
        field: {value: i for i, value in enumerate(sorted({attrs[field] for attrs in train_attrs}), start=1)}
        for field in RULE_FIELDS
    }
    directions = {value: i for i, value in enumerate(
        sorted({value for attrs in train_attrs for value in attrs["LaneDirection"]}), start=1)}
    splits = {"train": [], "val": []}
    for scene in scenes:
        split, uid = scene["split"], scene["uid"]
        if split not in splits:
            continue
        data = root / scene["data_path"]
        inputs = official.get_item_for_mee(data, data.with_name("label.json"), timestamps[uid])
        points, vec_ids, instances, board = inputs
        candidate_ids = vec_ids[vec_ids.ne(-1)].tolist()
        if candidate_ids != [int(cid) for cid in scene["candidate_centerline_ids"]]:
            raise ValueError(f"{uid} 的官方 MEE 中心线与标注顺序不一致")
        if not torch.isfinite(points).all() or not torch.isfinite(board).all():
            raise ValueError(f"{uid} 的地图投影含有非有限值")
        attrs = [row["attr_info"] for row in scene["rules"]]
        targets = torch.tensor([row["targets"] for row in scene["rules"]], dtype=torch.float32)
        if not attrs or not candidate_ids or targets.shape != (len(attrs), len(candidate_ids)):
            raise ValueError(f"{uid} 的关联标签维度有误")
        fields = torch.tensor([[vocab[field].get(rule[field], 0) for field in RULE_FIELDS] for rule in attrs])
        direction_features = torch.zeros(len(attrs), len(directions) + 1)
        for i, rule in enumerate(attrs):
            for direction in rule["LaneDirection"]:
                direction_features[i, directions.get(direction, 0)] = 1
        splits[split].append(Example(uid, inputs, fields, direction_features, targets))
    if not all(splits.values()):
        raise ValueError("关联清单须包含训练集和验证集")
    return splits, [len(vocab[field]) + 1 for field in RULE_FIELDS], len(directions) + 1


class AssociationPretrainer(nn.Module):
    def __init__(self, official, config, field_sizes, direction_size):
        super().__init__()
        width = 256
        self.vector_encoder = official.VecEncodrNet(config)
        self.prompt_encoder = official.PromptEncodrNet()
        self.fields = nn.ModuleList(nn.Embedding(size, width) for size in field_sizes)
        self.directions = nn.Linear(direction_size, width, bias=False)
        self.board = nn.Linear(512, width)
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, points, vec_ids, instances, board, fields, directions):
        lanes = self.vector_encoder(points, instances)[vec_ids.ne(-1)]
        rules = self.directions(directions) + self.board(self.prompt_encoder(board))
        for column, embedding in enumerate(self.fields):
            rules = rules + embedding(fields[:, column])
        pairs = torch.cat((lanes.unsqueeze(0).expand(len(rules), -1, -1),
                           rules.unsqueeze(1).expand(-1, len(lanes), -1)), dim=-1)
        return self.head(pairs).squeeze(-1)


def example_logits(model, example, device):
    inputs = (*example.map_inputs, example.fields, example.directions)
    # 官方 Fourier 编码将坐标转为 BF16，autocast 让参数保留 FP32。
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        logits = model(*(value.to(device) for value in inputs))
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"{example.uid} 的关联 logits 非有限")
    return logits.float(), example.targets.to(device)


def train_epoch(model, examples, optimizer, device, accumulation):
    model.train()
    total, count = 0.0, 0
    for start in range(0, len(examples), accumulation):
        group = examples[start:start + accumulation]
        pairs = sum(row.targets.numel() for row in group)
        optimizer.zero_grad(set_to_none=True)
        for example in group:
            logits, targets = example_logits(model, example, device)
            loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum")
            (loss / pairs).backward()
            total += loss.item()
            count += targets.numel()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return total / count


@torch.no_grad()
def evaluate(model, examples, device):
    model.eval()
    rows = [example_logits(model, sample, device) for sample in examples]
    logits = torch.cat([values.flatten().cpu() for values, _ in rows])
    labels = torch.cat([targets.flatten().cpu().bool() for _, targets in rows])
    scores = logits.sigmoid()
    ranking = Counter()
    for values, targets in rows:
        for row, positive in zip(values, targets.bool(), strict=True):
            if positive.any() and (~positive).any():
                ranking["rules"] += 1
                ranking["errors"] += int(row[positive].min() <= row[~positive].max())

    def threshold_metrics(threshold):
        predicted = scores >= threshold
        tp = int((predicted & labels).sum())
        fp = int((predicted & ~labels).sum())
        fn = int((~predicted & labels).sum())
        return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
                "f1": 2 * tp / max(1, 2 * tp + fp + fn)}

    result = max((threshold_metrics(i / 100) for i in range(1, 100)),
                 key=lambda row: (row["f1"], -row["fp"], row["threshold"]))
    return {**result, "rank_errors": ranking["errors"], "rankable_rules": ranking["rules"],
            "bce": F.binary_cross_entropy_with_logits(logits, labels.float()).item()}


def export_backbone(output, model, official, config, epoch, metrics):
    state = {name: {key: value.detach().cpu() for key, value in
                    getattr(model, name).state_dict().items()} for name in ENCODERS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        torch.save({"format": "rulevlm_mee_encoders_v1", "epoch": epoch, "val": metrics, **state}, staged)
        saved = torch.load(staged, map_location="cpu", weights_only=True)
        fresh = official.build_slam(config)
        for name in ENCODERS:
            getattr(fresh, name).load_state_dict(saved[name], strict=True)
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--uid2ts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/mee_rulevlm_mini_init.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--grad-accum", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-data", action="store_true", help="仅校验地图输入和关联标签")
    args = parser.parse_args()
    manifest, timestamps, output = (p.resolve() for p in (args.manifest, args.uid2ts, args.output))
    os.chdir(ROOT)
    official = importlib.import_module("qwen-vl-chat.mee")
    config = yaml.safe_load((ROOT / "qwen-vl-chat/mee.yaml").read_text(encoding="utf-8"))
    splits, field_sizes, direction_size = make_examples(manifest, read_json(timestamps), official)
    for split, examples in splits.items():
        print(f"{split} | 场景 {len(examples)} | 规则 {sum(len(row.targets) for row in examples)} | "
              f"关联正例 {int(sum(row.targets.sum() for row in examples))}", flush=True)
    if args.check_data:
        return
    if min(args.epochs, args.grad_accum) <= 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs、grad-accum 和 learning-rate 须为有效正数")
    if output.exists():
        parser.error(f"输出已存在，请选择新文件：{output}")
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA 训练需要支持 BF16 的 GPU")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = AssociationPretrainer(official, config, field_sizes, direction_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.02)
    train = splits["train"]
    best = None
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        loss = train_epoch(model, train, optimizer, device, args.grad_accum)
        val = evaluate(model, splits["val"], device)
        print(f"Epoch {epoch}/{args.epochs} | train BCE {loss:.6f} | val {val}", flush=True)
        key = (val["f1"], -val["rank_errors"], -val["bce"])
        if best is None or key > best:
            export_backbone(output, model, official, config, epoch, val)
            best = key
            print(f"已保存并用官方 MEE 严格重载编码器 | {output}", flush=True)


if __name__ == "__main__":
    main()
