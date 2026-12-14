"""从已有的 VLE 批量裁剪和 OCR 结果构造候选与配对清单。"""

import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image

from .detect_vle_arrows import arrow_candidates
from .prepare_mee_data import write_manifest
from .prepare_vle_data import group_targets, load_manual_sources


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_groups_manifest(batch_dir, manual_symbols, manual_text=None):
    summary = load_json(batch_dir / "summary.json")
    min_overlap = summary["min_overlap"]
    manual_text = manual_text or {}
    samples = []
    totals = Counter()
    for scene in summary["samples"]:
        uid = scene["uid"]
        category = scene["category"]
        image_path = Path(scene["directory"]) / "sign.png"
        scene_dir = batch_dir / image_path.parent
        text_items = load_json(scene_dir / "ocr_detections.json")["items"]
        regions = load_json(scene_dir / "rule_regions.json")
        is_train = scene["split"] == "train"
        if is_train:
            text_items.extend(manual_text.get(uid, []))
        use_manual = is_train and uid in manual_symbols
        symbols = manual_symbols[uid] if use_manual else []
        symbol_source = "manual" if use_manual else None
        with Image.open(batch_dir / image_path) as image:
            image_size = image.size
            if symbol_source is None and category == "DirectionLane":
                symbols = arrow_candidates(image)
                symbol_source = "white_arrow_components"

        items = [*text_items, *symbols]
        groups = group_targets(items, regions, image_size, min_overlap)
        pairs = groups["pairs"]
        kind_by_id = {item["id"]: item["kind"] for item in items}
        positives = sum(pair["target"] for pair in pairs)
        negatives = len(pairs) - positives
        totals.update({
            "scenes": 1,
            "scenes_with_pairs": int(bool(pairs)),
            "scenes_with_both_labels": int(positives > 0 and negatives > 0),
            "positives": positives,
            "negatives": negatives,
            "text_symbol_pairs": sum(
                kind_by_id[pair["left_id"]] != kind_by_id[pair["right_id"]] for pair in pairs
            ),
        })
        samples.append({
            "uid": uid, "category": category, "split": scene["split"],
            "image_path": image_path.as_posix(), "symbol_source": symbol_source,
            "items": items, "pairs": pairs,
        })

    output = batch_dir / "vle_group_dataset.json"
    write_manifest(output, {"min_overlap": min_overlap, "totals": dict(totals), "samples": samples})
    print(f"场景 {totals['scenes']}，可配对 {totals['scenes_with_pairs']}，"
          f"同时有正负对 {totals['scenes_with_both_labels']}")
    print(f"正对 {totals['positives']}，负对 {totals['negatives']}，文字与符号配对 {totals['text_symbol_pairs']}")
    print(f"已写入 {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path, help="包含 summary.json 和样本子目录的批量输出目录")
    args = parser.parse_args()
    manual_symbols = load_json(Path(__file__).with_name("vle_manual_symbols.json"))["scenes"]
    prepare_groups_manifest(args.batch_dir, manual_symbols, load_manual_sources().get("text"))


if __name__ == "__main__":
    main()
