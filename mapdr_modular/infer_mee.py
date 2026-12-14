"""将 VLE 输出的规则关联到指定 MapDR 场景的中心线。"""

import argparse
import json
from pathlib import Path

import torch

from .mee import ModularMEE
from .mee_data import MEEDataset
from .prepare_vle_data import write_json


def load_mee(dataset, checkpoint, device):
    if dataset.vocab != checkpoint["rule_vocab"]:
        raise ValueError("关联清单的规则词表与训练时不同")
    if not checkpoint.get("paper"):
        raise ValueError("请提供论文规格的 MEE 权重 mee_paper_best.pt")
    model = ModularMEE(dataset.rule_vocab_sizes)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint["threshold"]


@torch.inference_mode()
def predict_associations(payload, dataset, scene, stage, device):
    rules = payload["rules"]
    if not rules:
        return payload
    model, threshold = stage
    _, inputs = dataset.scene_geometry(scene)
    inputs.update(dataset.encode_rule_attributes([rule["attr_info"] for rule in rules.values()]))
    logits = model(**{name: value.to(device) for name, value in inputs.items()})
    selected = (logits.sigmoid() >= threshold).cpu().tolist()
    candidates = scene["candidate_centerline_ids"]
    return {
        **payload,
        "rules": {key: {**rule, "centerline": [int(cid) for cid, keep in zip(candidates, row) if keep]}
                  for (key, rule), row in zip(rules.items(), selected)},
    }


def associate_rules(payload, dataset, scene, checkpoint, device):
    if not payload["rules"]:
        return payload
    stage = load_mee(dataset, checkpoint, device)
    return predict_associations(payload, dataset, scene, stage, device)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rules", type=Path, help="infer_vle 的 JSON 输出")
    parser.add_argument("--uid", required=True)
    parser.add_argument("--manifest", type=Path, default=root / "mini_associations.json")
    parser.add_argument("--checkpoint", type=Path, default=root / "mee_paper_best.pt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output and args.output.resolve() in {path.resolve() for path in (args.rules, args.manifest, args.checkpoint)}:
        parser.error("输出路径应与输入文件不同")
    dataset = MEEDataset(args.manifest)
    scene = next((record for record in dataset.scenes if record["uid"] == args.uid), None)
    if scene is None:
        parser.error(f"关联清单中没有场景 {args.uid}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    output = associate_rules(rules, dataset, scene, checkpoint, torch.device(args.device))
    if args.output:
        write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
