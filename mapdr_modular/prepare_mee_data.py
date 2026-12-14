"""从 MapDR-mini 原始场景生成独立 MEE 的关联监督清单。"""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import tempfile


def load_scene(scene_dir, dataset_root):
    data_path = scene_dir / "data.json"
    label_path = scene_dir / "label.json"
    image_dir = scene_dir / "img"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"缺少图片目录 {image_dir}")
    data = json.loads(data_path.read_text(encoding="utf-8"))
    labels = json.loads(label_path.read_text(encoding="utf-8"))

    # 沿用 data.json 中的中心线遍历顺序，保留原始矢量 ID。
    candidates = [key for key, vector in data["vector"].items() if vector["type"] == "3"]
    if not candidates:
        raise ValueError(f"场景 {scene_dir.name} 没有候选中心线")
    candidate_set = set(candidates)
    rules = []
    for rule_id, label in labels.items():
        positives = {str(vec_id) for vec_id in label["centerline"]}
        invalid = positives - candidate_set
        if invalid:
            raise ValueError(f"场景 {scene_dir.name} 的规则 {rule_id} 引用了无效中心线 {sorted(invalid)}")
        rules.append({
            "rule_id": rule_id,
            "attr_info": label["attr_info"],
            "semantic_polygon": label["semantic_polygon"],
            "targets": [int(candidate in positives) for candidate in candidates],
        })

    return {
        "uid": scene_dir.name,
        "category": scene_dir.parent.name,
        "data_path": data_path.relative_to(dataset_root).as_posix(),
        "image_dir": image_dir.relative_to(dataset_root).as_posix(),
        "candidate_centerline_ids": candidates,
        "rules": rules,
    }


def assign_splits(scenes, seed):
    """按类别进行可重复的场景级划分，mini 每类为 16/2/2。"""
    groups = defaultdict(list)
    for scene in scenes:
        groups[scene["category"]].append(scene)
    rng = random.Random(seed)
    for category, group in sorted(groups.items()):
        if len(group) < 3:
            raise ValueError(f"类别 {category} 少于 3 个场景，无法划分三个集合")
        rng.shuffle(group)
        holdout = max(1, len(group) // 10)
        train_end = len(group) - 2 * holdout
        val_end = len(group) - holdout
        for i, scene in enumerate(group):
            scene["split"] = "train" if i < train_end else "val" if i < val_end else "test"


def write_manifest(output, manifest):
    # 校验通过后原子替换清单，以便安全重跑。
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    work_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=work_dir.parents[1] / "data/MapDR-mini/mapdr_mini")
    parser.add_argument("--output", type=Path, default=work_dir / "mini_associations.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect-uid", help="打印指定场景的候选车道及二值矩阵")
    args = parser.parse_args()
    dataset_root = args.dataset_root.resolve()
    output = args.output.resolve()
    scene_dirs = sorted(path for path in dataset_root.glob("*/*") if path.is_dir())
    if not scene_dirs:
        parser.error(f"未找到类别/场景目录 {dataset_root}")
    if len({path.name for path in scene_dirs}) != len(scene_dirs):
        parser.error("发现重复场景 UID")
    if output.name in {"data.json", "label.json"} and output.is_relative_to(dataset_root):
        parser.error("请选择独立的输出文件，避免覆盖原始标注")
    scenes = [load_scene(path, dataset_root) for path in scene_dirs]
    inspected = None
    if args.inspect_uid is not None:
        inspected = next((scene for scene in scenes if scene["uid"] == args.inspect_uid), None)
        if inspected is None:
            parser.error(f"未找到场景 UID {args.inspect_uid}")
    assign_splits(scenes, args.seed)

    split_counts = Counter(scene["split"] for scene in scenes)
    rules = [rule for scene in scenes for rule in scene["rules"]]
    candidate_pairs = sum(len(rule["targets"]) for rule in rules)
    positives = sum(sum(rule["targets"]) for rule in rules)
    write_manifest(output, {
        "dataset_root": Path(os.path.relpath(dataset_root, output.parent)).as_posix(),
        "split_seed": args.seed,
        "scenes": scenes,
    })
    print(f"写入 {output}")
    print(f"场景 {len(scenes)}，规则 {len(rules)}，候选对 {candidate_pairs}，正例 {positives}，负例 {candidate_pairs - positives}")
    print("场景划分 " + ", ".join(f"{name}={split_counts[name]}" for name in ("train", "val", "test")))
    if inspected is not None:
        print(f"\n场景 {inspected['uid']}（{inspected['split']}）")
        print(f"候选中心线 ID {inspected['candidate_centerline_ids']}")
        for rule in inspected["rules"]:
            print(f"rule_id={rule['rule_id']} RuleIndex={rule['attr_info']['RuleIndex']} targets={rule['targets']}")


if __name__ == "__main__":
    main()
