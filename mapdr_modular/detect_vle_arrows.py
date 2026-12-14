"""从蓝底方向标牌裁剪图中提取白色箭头候选。"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from .prepare_vle_data import write_json


def arrow_candidates(image):
    """按颜色分离浅色笔画，再按连通域尺寸过滤边框和车道线。"""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    brightest = rgb.max(axis=2)
    darkest = rgb.min(axis=2)
    light_strokes = (darkest >= 65) & (brightest - darkest <= 0.35 * brightest)
    components, _ = label(light_strokes, structure=np.ones((3, 3), dtype=bool))
    width, height = image.size
    boxes = []
    for rows, cols in find_objects(components):
        box_width = cols.stop - cols.start
        box_height = rows.stop - rows.start
        if (0.045 * width <= box_width <= 0.32 * width
                and 0.11 * height <= box_height <= 0.72 * height
                and 0.25 <= box_width / box_height <= 2.7):
            boxes.append([cols.start, rows.start, cols.stop, rows.stop])

    return [
        {"id": f"arrow_{index}", "kind": "symbol", "text": "箭头", "bbox_xyxy": box}
        for index, box in enumerate(sorted(boxes))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="输入标牌裁剪图 sign.png")
    parser.add_argument("--output", type=Path, help="默认在图片同目录写入 symbol_detections.json")
    args = parser.parse_args()
    output = args.output or args.image.with_name("symbol_detections.json")
    if not args.image.is_file():
        parser.error(f"找不到裁剪图 {args.image}")
    if output.resolve() == args.image.resolve():
        parser.error("输出路径应与输入图片不同")

    with Image.open(args.image) as image:
        items = arrow_candidates(image)
    write_json(output, {"source": "white_arrow_components", "items": items})
    for item in items:
        print(item["id"], item["bbox_xyxy"])
    print(f"箭头候选 {len(items)} 个，已写入 {output}")


if __name__ == "__main__":
    main()
