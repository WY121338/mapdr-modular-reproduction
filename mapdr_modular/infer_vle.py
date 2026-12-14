"""用分组与理解两个独立的 VLE 权重，从标牌与候选提取规则。"""

import argparse
from itertools import combinations
import json
from pathlib import Path

import torch

from .prepare_vle_data import write_json
from .train_vle import to_device
from .vle import CATEGORY_FIELDS, DIRECTIONS, TEXT_ROLES, VLEClustering, VLEUnderstanding
from .vle_data import collate_inputs, encode_sign, load_json, make_tokenizer


def decode_groups(scores, threshold):
    """完全链接聚类。合并后的组内任一候选对都须满足阈值。"""
    groups = [[index] for index in range(len(scores))]
    while len(groups) > 1:
        best_similarity, merge = -float("inf"), None
        for left, right in combinations(range(len(groups)), 2):
            similarity = min(scores[a][b] for a in groups[left] for b in groups[right])
            if similarity > best_similarity:
                best_similarity, merge = similarity, (left, right)
        if best_similarity < threshold:
            break
        left, right = merge
        groups[left].extend(groups.pop(right))
    return [sorted(group) for group in groups]


def decode_rule(output, index, items, classes):
    attributes = {field: classes[field][output[field][index].argmax().item()] for field in CATEGORY_FIELDS}
    directions = [direction for direction, value in zip(DIRECTIONS, output["LaneDirection"][index].tolist())
                  if direction != "None" and value >= 0]
    attributes["LaneDirection"] = directions or ["None"]
    values = {role: [] for role in TEXT_ROLES[1:]}
    role_ids = output["text_roles"][index].argmax(dim=-1).tolist()
    for item, role in zip(items, role_ids):
        if item["kind"] == "text" and role != 0 and item["text"] not in values[TEXT_ROLES[role]]:
            values[TEXT_ROLES[role]].append(item["text"])
    for role, texts in values.items():
        attributes[role] = ";".join(texts) if texts else "None"
    return attributes


def load_stage(path, stage, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["stage"] != stage:
        raise ValueError(f"{path} 不是 {stage} 阶段的权重")
    tokenizer = make_tokenizer(checkpoint["bert"])
    classes = checkpoint["classes"]
    args = (len(tokenizer), tokenizer.pad_token_id)
    model = VLEClustering(*args) if stage == "cluster" else VLEUnderstanding(*args, classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), tokenizer, classes, checkpoint["threshold"]


@torch.inference_mode()
def predict_groups(image, items, stage, device):
    if not items:
        return []
    cluster, tokenizer, _, threshold = stage
    encoded = encode_sign(tokenizer, image, items)
    inputs = to_device(collate_inputs([encoded], tokenizer.pad_token_id), device)
    scores = cluster(**inputs)[0].tolist()
    return [[items[index] for index in group] for group in decode_groups(scores, threshold)]


@torch.inference_mode()
def predict_rules(image, groups, stage, device):
    if not groups:
        return {"groups": [], "rules": {}}
    understand, tokenizer, classes, _ = stage
    encoded = [encode_sign(tokenizer, image, group) for group in groups]
    inputs = to_device(collate_inputs(encoded, tokenizer.pad_token_id), device)
    # CPU 解码前须等 GPU 输出复制完成。
    output = {field: logits.cpu() for field, logits in understand(**inputs).items()}
    return {
        "groups": [[item["id"] for item in group] for group in groups],
        "rules": {str(index): {"attr_info": decode_rule(output, index, group, classes)}
                  for index, group in enumerate(groups)},
    }


def extract_rules(image, items, cluster_path, understand_path, device):
    if not items:
        return {"groups": [], "rules": {}}
    cluster = load_stage(cluster_path, "cluster", device)
    groups = predict_groups(image, items, cluster, device)
    del cluster
    understand = load_stage(understand_path, "understand", device)
    return predict_rules(image, groups, understand, device)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--detections", type=Path, action="append", required=True, help="可重复指定候选 JSON")
    parser.add_argument("--cluster", type=Path, default=root / "vle_cluster_best.pt")
    parser.add_argument("--understand", type=Path, default=root / "vle_understand_best.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = [args.image, *args.detections, args.cluster, args.understand]
    if args.output and args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("输出路径应与输入文件不同")
    items = [item for path in args.detections for item in load_json(path)["items"]]
    if len({item["id"] for item in items}) != len(items):
        parser.error("候选 ID 重复")
    result = extract_rules(args.image, items, args.cluster, args.understand, torch.device(args.device))
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
