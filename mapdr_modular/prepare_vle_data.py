"""生成 VLE 标牌裁剪、规则区域以及候选项分组监督。"""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_manual_sources():
    """读取手工确认的选帧覆盖与文字候选。"""
    path = Path(__file__).with_name("vle_manual_sources.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def prepare_crop(scene_dir, output_dir):
    from .mee_data import project_points, select_frame

    data = json.loads((scene_dir / "data.json").read_text(encoding="utf-8"))
    labels = json.loads((scene_dir / "label.json").read_text(encoding="utf-8"))
    image_dir = scene_dir / "img"
    intrinsic = np.asarray(data["camera_intrinsic_matrix"])
    timestamp = load_manual_sources().get("frames", {}).get(scene_dir.name)
    if timestamp is None:
        timestamp, board = select_frame(data, image_dir)
    else:
        board, depth = project_points(data["traffic_board_pose"], intrinsic, data["camera_pose"][timestamp])
        if not np.isfinite(board).all() or np.any(depth <= 0):
            raise ValueError(f"场景 {scene_dir.name} 的手工选帧无法投影标牌")
    with Image.open(image_dir / f"{timestamp}.jpg") as frame:
        image = frame.convert("RGB")
    lo, hi = board.min(axis=0), board.max(axis=0)
    margin = 0.10 * (hi - lo)
    left, top = np.maximum(0, np.floor(lo - margin)).astype(int)
    right, bottom = np.minimum(image.size, np.ceil(hi + margin)).astype(int)
    if right <= left or bottom <= top:
        raise ValueError(f"场景 {scene_dir.name} 的标牌裁剪框为空")

    pose = data["camera_pose"][timestamp]
    regions = {}
    for rule_id, rule in labels.items():
        pixels, depth = project_points(rule["semantic_polygon"], intrinsic, pose)
        if len(pixels) < 3 or not np.isfinite(pixels).all() or np.any(depth <= 0):
            raise ValueError(f"场景 {scene_dir.name} 的规则 {rule_id} 无法投影有效多边形")
        regions[rule_id] = {
            "polygon_in_crop": (pixels - [left, top]).tolist(),
            "attr_info": rule["attr_info"],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    crop = image.crop((left, top, right, bottom))
    crop.save(output_dir / "sign.png")
    write_json(output_dir / "rule_regions.json", regions)
    print(f"场景 {scene_dir.name}，帧 {timestamp}，裁剪尺寸 {crop.size}，规则区域 {len(regions)} 个")
    print(f"已写入 {output_dir / 'sign.png'} 和 {output_dir / 'rule_regions.json'}")


def group_targets(items, regions, image_size, min_overlap=0.5):
    """按候选框面积的覆盖比例匹配规则，仅为匹配明确的候选构造配对。"""
    width, height = image_size
    masks = {}
    for rule_id, rule in regions.items():
        mask = Image.new("L", image_size)
        polygon = [tuple(point) for point in rule["polygon_in_crop"]]
        ImageDraw.Draw(mask).polygon(polygon, fill=1)
        masks[rule_id] = np.asarray(mask)

    assignments = {}
    skipped = []
    seen = set()
    for item in items:
        item_id = item["id"]
        if item_id in seen:
            raise ValueError(f"候选 ID 重复 {item_id}")
        seen.add(item_id)
        x0, y0, x1, y1 = item["bbox_xyxy"]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"候选框超出裁剪图范围 {item_id}")
        overlaps = {rule_id: float(mask[y0:y1, x0:x1].mean()) for rule_id, mask in masks.items()}
        matches = [rule_id for rule_id, ratio in overlaps.items() if ratio >= min_overlap]
        if len(matches) == 1:
            assignments[item_id] = matches[0]
        else:
            skipped.append({"item_id": item_id, "reason": "ambiguous" if matches else "unmatched"})

    pairs = [
        {"left_id": a, "right_id": b, "target": int(assignments[a] == assignments[b])}
        for a, b in combinations(assignments, 2)
    ]
    return {"assignments": assignments, "pairs": pairs, "skipped": skipped}


def prepare_groups(sample_dir, detection_paths, output, min_overlap):
    with Image.open(sample_dir / "sign.png") as image:
        size = image.size
    regions = json.loads((sample_dir / "rule_regions.json").read_text(encoding="utf-8"))
    items = []
    for path in detection_paths:
        items.extend(json.loads(path.read_text(encoding="utf-8"))["items"])
    result = group_targets(items, regions, size, min_overlap)
    write_json(output, result)
    positives = sum(pair["target"] for pair in result["pairs"])
    print("匹配结果", result["assignments"])
    print(f"配对 {len(result['pairs'])}，正例 {positives}，负例 {len(result['pairs']) - positives}，"
          f"跳过候选 {len(result['skipped'])}")
    print(f"已写入 {output}")
    return {
        "candidates": len(items),
        "matched": len(result["assignments"]),
        "skipped": len(result["skipped"]),
        "positives": positives,
        "negatives": len(result["pairs"]) - positives,
    }


def prepare_batch(manifest_path, output_dir, ocr_python, split, limit_per_category, min_overlap):
    from .prepare_mee_data import write_manifest

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_root = (manifest_path.resolve().parent / manifest["dataset_root"]).resolve()
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(dataset_root):
        raise ValueError("请把批量输出写到原始数据集目录之外")

    selected = []
    by_category = Counter()
    for scene in manifest["scenes"]:
        category = scene["category"]
        if split and scene["split"] != split:
            continue
        if limit_per_category is not None and by_category[category] >= limit_per_category:
            continue
        selected.append(scene)
        by_category[category] += 1
    if not selected:
        raise ValueError("没有符合条件的场景")

    sample_dirs = []
    for scene in selected:
        sample_dir = output_dir / scene["split"] / scene["category"] / scene["uid"]
        prepare_crop((dataset_root / scene["data_path"]).parent, sample_dir)
        sample_dirs.append(sample_dir)

    print(f"启动 OCR，处理 {len(sample_dirs)} 张裁剪图", flush=True)
    subprocess.run([
        str(ocr_python.absolute()), "-m", "mapdr_modular.ocr_vle",
        *(str(sample_dir / "sign.png") for sample_dir in sample_dirs),
    ], check=True)

    totals = Counter()
    samples = []
    for scene, sample_dir in zip(selected, sample_dirs):
        counts = prepare_groups(
            sample_dir, [sample_dir / "ocr_detections.json"], sample_dir / "group_pairs.json", min_overlap,
        )
        totals.update(counts)
        totals["scenes_without_pairs"] += counts["positives"] + counts["negatives"] == 0
        samples.append({
            "uid": scene["uid"], "split": scene["split"], "category": scene["category"],
            "directory": sample_dir.relative_to(output_dir).as_posix(), **counts,
        })
    summary_path = output_dir / "summary.json"
    write_manifest(summary_path, {
        "min_overlap": min_overlap, "totals": {"scenes": len(samples), **totals}, "samples": samples,
    })
    print(f"汇总 {len(samples)} 个场景，正例 {totals['positives']}，负例 {totals['negatives']}，"
          f"无配对场景 {totals['scenes_without_pairs']}。已写入 {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    crop = commands.add_parser("crop", help="选帧、裁剪标牌并投影原始规则区域")
    crop.add_argument("scene_dir", type=Path, help="包含 data.json、label.json 和 img 的原始场景目录")
    crop.add_argument("output_dir", type=Path)

    group = commands.add_parser("group", help="匹配文字或符号框并生成分组标签")
    group.add_argument("sample_dir", type=Path, help="包含 sign.png 和 rule_regions.json 的样本目录")
    group.add_argument("--detections", action="append", type=Path,
                       help="候选文件路径，可重复指定；默认读取样本目录的 ocr_detections.json")
    group.add_argument("--output", type=Path, help="默认在样本目录下写入 group_pairs.json")
    group.add_argument("--min-overlap", type=float, default=0.5)

    batch = commands.add_parser("batch", help="沿用 MEE 清单，批量裁剪、运行 OCR 和生成分组监督")
    batch.add_argument("output_dir", type=Path)
    batch.add_argument("--manifest", type=Path, default=Path(__file__).with_name("mini_associations.json"))
    batch.add_argument("--ocr-python", required=True, type=Path, help="已安装 PaddleOCR 的 Python 路径")
    batch.add_argument("--split", choices=("train", "val", "test"))
    batch.add_argument("--limit-per-category", type=int, help="每个类别最多处理的场景数")
    batch.add_argument("--min-overlap", type=float, default=0.5)
    args = parser.parse_args()

    if hasattr(args, "min_overlap") and not 0 < args.min_overlap <= 1:
        parser.error("--min-overlap 必须在 (0, 1] 内")
    if args.command == "crop":
        prepare_crop(args.scene_dir, args.output_dir)
    elif args.command == "batch":
        if args.limit_per_category is not None and args.limit_per_category <= 0:
            parser.error("--limit-per-category 必须是正整数")
        if not args.ocr_python.is_file():
            parser.error(f"找不到 OCR Python {args.ocr_python}")
        prepare_batch(args.manifest, args.output_dir, args.ocr_python, args.split,
                      args.limit_per_category, args.min_overlap)
    else:
        paths = args.detections or [args.sample_dir / "ocr_detections.json"]
        output = args.output or args.sample_dir / "group_pairs.json"
        inputs = [*paths, args.sample_dir / "sign.png", args.sample_dir / "rule_regions.json"]
        if output.resolve() in {path.resolve() for path in inputs}:
            parser.error("分组标签输出路径应与输入文件不同")
        prepare_groups(args.sample_dir, paths, output, args.min_overlap)


if __name__ == "__main__":
    main()
