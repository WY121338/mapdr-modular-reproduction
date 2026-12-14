"""对独立划分的 MapDR 场景运行 VLE–MEE 并计算 R.E. 与 Overall。"""

import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image
import torch

from .detect_vle_arrows import arrow_candidates
from .detect_vle_symbols import SymbolDetector
from .infer_mee import load_mee, predict_associations
from .infer_vle import load_stage, predict_groups, predict_rules
from .mee_data import MEEDataset
from .prepare_vle_data import group_targets
from .prepare_mee_data import write_manifest
from .vle_data import load_json


def ground_truth_rules(scene):
    candidates = scene["candidate_centerline_ids"]
    return {
        rule["rule_id"]: {
            "attr_info": rule["attr_info"],
            "centerline": [int(cid) for cid, label in zip(candidates, rule["targets"]) if label],
        }
        for rule in scene["rules"]
    }


def rule_key(attributes):
    # 与公开评估口径一致。比较全部属性，方向列表的顺序不计入差异。
    values = {**attributes, "LaneDirection": sorted(attributes["LaneDirection"])}
    return json.dumps(values, ensure_ascii=False, sort_keys=True)


def collect_keys(rules):
    rule_keys, edge_keys = Counter(), Counter()
    for rule in rules.values():
        key = rule_key(rule["attr_info"])
        rule_keys[key] += 1
        edge_keys.update((key, int(cid)) for cid in rule["centerline"])
    return rule_keys, edge_keys


def score_scene(predicted, truth):
    predicted_rules, predicted_edges = collect_keys(predicted)
    true_rules, true_edges = collect_keys(truth)
    counts = {}
    for name, pred, gold in (("RE", predicted_rules, true_rules), ("Overall", predicted_edges, true_edges)):
        counts[name] = {
            "tp": sum((pred & gold).values()),
            "predicted": sum(pred.values()),
            "ground_truth": sum(gold.values()),
        }
    return counts


def metrics(counts):
    tp, predicted, truth = counts["tp"], counts["predicted"], counts["ground_truth"]
    return {
        **counts, "fp": predicted - tp, "fn": truth - tp,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / truth if truth else 0.0,
        "f1": 2 * tp / (predicted + truth) if predicted + truth else 0.0,
    }


def batch_rows(batch_dir, scenes, split):
    expected = {scene["uid"]: scene for scene in scenes}
    rows = load_json(batch_dir / "summary.json")["samples"]
    seen = set()
    for row in rows:
        uid = row["uid"]
        if uid in seen or uid not in expected or row["split"] != split or row["category"] != expected[uid]["category"]:
            raise ValueError(f"{batch_dir} 的场景 {uid} 与 {split} 关联清单不一致")
        seen.add(uid)
    if not rows or seen != expected.keys():
        missing = sorted(expected.keys() - seen)
        raise ValueError(f"{batch_dir} 应包含完整 {split} 划分，缺少场景 {missing}")
    return [(expected[row["uid"]], batch_dir / row["directory"]) for row in rows]


def scene_candidates(scene, directory, symbol_detector):
    items = load_json(directory / "ocr_detections.json")["items"]
    check_arrows = scene["category"] == "DirectionLane"
    if check_arrows or (not items and symbol_detector is not None):
        with Image.open(directory / "sign.png") as image:
            if check_arrows:
                items.extend(arrow_candidates(image))
            if not items and symbol_detector is not None:
                items = symbol_detector.predict(image)
    return items


def audit_candidates(rows, symbol_detector, min_overlap):
    totals = Counter()
    samples = []
    for scene, directory in rows:
        items = scene_candidates(scene, directory, symbol_detector)
        regions = load_json(directory / "rule_regions.json")
        with Image.open(directory / "sign.png") as image:
            matches = group_targets(items, regions, image.size, min_overlap)
        counts = {
            "rules": len(regions),
            "rules_with_candidate": len(set(matches["assignments"].values())),
            "empty_scenes": int(not items),
            "rules_in_empty_scenes": len(regions) if not items else 0,
            "candidates": len(items),
            "unmatched_candidates": len(matches["skipped"]),
        }
        totals.update(counts)
        samples.append({
            "uid": scene["uid"], "category": scene["category"], "candidates": items,
            "assignments": matches["assignments"], "skipped": matches["skipped"], "counts": counts,
        })
    print(f"规则区域有唯一匹配候选 {totals['rules_with_candidate']}/{totals['rules']}，"
          f"空候选场景 {totals['empty_scenes']}/{len(rows)}，"
          f"未匹配候选 {totals['unmatched_candidates']}/{totals['candidates']}")
    return {"min_overlap": min_overlap, "metrics": dict(totals), "samples": samples}


def evaluate(args, dataset, rows, symbol_detector):
    device = torch.device(args.device)
    cluster = load_stage(args.cluster, "cluster", device)
    understand = load_stage(args.understand, "understand", device)
    checkpoint = torch.load(args.mee, map_location="cpu", weights_only=True)
    mee = load_mee(dataset, checkpoint, device)
    del checkpoint

    totals = {name: Counter() for name in ("RE", "Overall")}
    samples = []
    for index, (scene, directory) in enumerate(rows, 1):
        image_path = directory / "sign.png"
        items = scene_candidates(scene, directory, symbol_detector)
        groups = predict_groups(image_path, items, cluster, device)
        rules = predict_rules(image_path, groups, understand, device)
        prediction = predict_associations(rules, dataset, scene, mee, device)
        truth = ground_truth_rules(scene)
        counts = score_scene(prediction["rules"], truth)
        for name, values in counts.items():
            totals[name].update(values)
        samples.append({
            "uid": scene["uid"], "category": scene["category"], "candidates": items,
            "prediction": prediction, "ground_truth": truth, "counts": counts,
        })
        print(f"{index}/{len(rows)} {scene['uid']} 候选={len(items)} "
              f"RE 命中={counts['RE']['tp']} Overall 命中={counts['Overall']['tp']}", flush=True)

    result = {name: metrics(values) for name, values in totals.items()}
    for name, summary in result.items():
        print(f"{name} | TP={summary['tp']} FP={summary['fp']} FN={summary['fn']} | "
              f"P={summary['precision']:.4f} R={summary['recall']:.4f} F1={summary['f1']:.4f}")
    return {"metrics": result, "samples": samples}


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-dir", type=Path, help="prepare_vle_data batch 的输出目录")
    parser.add_argument("--manifest", type=Path, default=root / "mini_associations.json")
    parser.add_argument("--cluster", type=Path, default=root / "vle_cluster_best.pt")
    parser.add_argument("--understand", type=Path, default=root / "vle_understand_best.pt")
    parser.add_argument("--mee", type=Path, default=root / "mee_paper_best.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--symbol-fallback", action="store_true", help="为原流程无候选的标牌提取符号")
    parser.add_argument("--candidates-only", action="store_true", help="只评估规则区域的候选覆盖，无需加载权重")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.batch_dir = args.batch_dir or root / f"vle_batch_{args.split}"
    output_stem = "candidate_coverage" if args.candidates_only else "evaluation"
    suffix = "_symbol_fallback" if args.symbol_fallback else ""
    args.output = args.output or args.batch_dir / f"{output_stem}{suffix}.json"
    annotations = root / "vle_manual_symbols.json"
    train_dir = root / "vle_batch_train"
    batch_summary = args.batch_dir / "summary.json"
    inputs = (args.manifest, args.cluster, args.understand, args.mee,
              batch_summary, annotations, train_dir / "summary.json")
    if args.output.resolve() in {path.resolve() for path in inputs} or args.output.name in {
        "sign.png", "rule_regions.json", "ocr_detections.json", "group_pairs.json", "vle_group_dataset.json",
    }:
        parser.error("评估输出路径应与输入文件不同")
    dataset = MEEDataset(args.manifest, split=args.split)
    rows = batch_rows(args.batch_dir, dataset.scenes, args.split)
    symbol_detector = SymbolDetector(train_dir, annotations) if args.symbol_fallback else None
    if args.candidates_only:
        report = audit_candidates(rows, symbol_detector, load_json(batch_summary)["min_overlap"])
    else:
        report = evaluate(args, dataset, rows, symbol_detector)
    write_manifest(args.output, {"split": args.split, "symbol_fallback": args.symbol_fallback, **report})
    print(f"已写入 {args.output}")


if __name__ == "__main__":
    main()
