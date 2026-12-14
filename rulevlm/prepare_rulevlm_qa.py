"""从 MapDR 场景清单生成 RuleVLM 的 train/val/test QA 和帧索引。"""

import argparse
import json
from pathlib import Path


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="MapDR 关联清单")
    parser.add_argument("--output", type=Path, required=True, help="尚未创建的 QA 输出目录")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_root = (manifest_path.parent / manifest["dataset_root"]).resolve()
    scenes = manifest["scenes"]
    splits = {name: [] for name in ("train", "val", "test")}
    scene_ids = {scene["uid"] for scene in scenes}
    if (
        len(scene_ids) != len(scenes)
        or {scene["split"] for scene in scenes} != splits.keys()
        or any(Path(uid).name != uid or uid in {"", ".", ".."} for uid in scene_ids)
    ):
        parser.error("关联清单须包含三个划分，且场景 UID 唯一")

    from dataset import gen_data

    output = args.output.resolve()
    output.mkdir(parents=True)
    flat_root = output / "mapdr_flat"
    flat_root.mkdir()
    gen_data.mapdr_dataset_dir = str(flat_root)
    gen_data.cropped_image_dir = str(output / "cropped_img")
    gen_data.visual_prompt_dir = str(output / "visual_prompt")
    Path(gen_data.cropped_image_dir).mkdir()
    Path(gen_data.visual_prompt_dir).mkdir()

    timestamps = {}
    for scene in scenes:
        uid, split = scene["uid"], scene["split"]
        flat_scene = flat_root / uid
        flat_scene.symlink_to((dataset_root / scene["data_path"]).parent, target_is_directory=True)
        data_path, label_path = flat_scene / "data.json", flat_scene / "label.json"
        timestamp, image_name, crop_path = gen_data.select_cropped_sign_image(
            uid, str(flat_scene / "img"), str(data_path),
        )
        row, _ = gen_data.get_format_data(
            len(splits[split]), uid, str(data_path), str(label_path), crop_path,
            timestamp, image_name, train_tmp_dir=None, is_shuffle=False,
        )
        splits[split].append(row)
        timestamps[uid] = timestamp

    for name, rows in splits.items():
        write_json(output / f"{name}.json", rows)
    write_json(output / "uid2ts.json", timestamps)
    print("QA 划分", {name: len(rows) for name, rows in splits.items()})
    print(f"QA 输出 {output}")
    print(f"将 qwen-vl-chat/config.json 的 mapdr_dir 设置为 {flat_root}")


if __name__ == "__main__":
    main()
