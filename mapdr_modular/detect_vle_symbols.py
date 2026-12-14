"""给无 OCR 候选的标牌提取图形框，并用训练集样本命名图形。"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .detect_vle_arrows import arrow_candidates
from .prepare_vle_data import write_json


WHITE_SYMBOLS = frozenset(("箭头", "汽车", "自行车", "公交车"))
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def blue_panel_boxes(image, rgb):
    """估计蓝底亮度，再提取浅色笔画连通域。"""
    height, width = rgb.shape[:2]
    red, green, blue = np.moveaxis(rgb, -1, 0)
    center = rgb[height // 4:height - height // 4, width // 4:width - width // 4]
    red_ref, green_ref, blue_ref = np.percentile(center, 35, axis=(0, 1))
    contrast = blue_ref - red_ref
    if contrast < 22 or blue_ref - green_ref < 9:
        return []

    scale = min(height, width)
    blue_pixels = (blue - red >= 20) & (blue - green >= 7) & (red <= red_ref + max(12, .35 * contrast))
    blue_pixels = ndimage.binary_closing(blue_pixels, iterations=max(1, round(.012 * scale)))
    components, count = ndimage.label(blue_pixels)
    if not count:
        return []
    sizes = np.bincount(components.ravel())[1:]
    largest = int(sizes.argmax()) + 1
    if sizes[largest - 1] < .15 * width * height:
        return []

    panel = ndimage.binary_fill_holes(components == largest)
    interior = ndimage.binary_erosion(panel, iterations=max(1, round(.045 * scale)))
    if not interior.any():
        return []
    background = np.percentile(red[interior], 25)
    strokes = interior & (red >= background + max(9, .29 * contrast))
    strokes = ndimage.binary_closing(strokes)
    components, _ = ndimage.label(strokes, structure=CONNECTIVITY)
    boxes = set()
    for index, (rows, cols) in enumerate(ndimage.find_objects(components), 1):
        box_width, box_height = cols.stop - cols.start, rows.stop - rows.start
        if (.045 * width <= box_width <= .79 * width
                and .11 * height <= box_height <= .65 * height
                and .24 <= box_width / box_height <= 3.3
                and (components[rows, cols] == index).mean() >= .15):
            boxes.add((cols.start, rows.start, cols.stop, rows.stop))

    # 同时检查绝对亮度分割，补充亮牌上被自适应掩码粘连的图案。
    for item in arrow_candidates(image):
        x0, y0, x1, y1 = item["bbox_xyxy"]
        if interior[y0:y1, x0:x1].mean() >= .9:
            boxes.add((x0, y0, x1, y1))
    return sorted(boxes)


def red_ring_symbols(rgb):
    """用红色轮廓定位圆牌，按圆心附近是否有红色笔画区分斜杠。"""
    height, width = rgb.shape[:2]
    red, green, blue = np.moveaxis(rgb, -1, 0)
    red_pixels = red - np.maximum(green, blue) >= 12
    red_pixels = ndimage.binary_closing(red_pixels, iterations=max(1, round(.018 * min(height, width))))
    components, _ = ndimage.label(red_pixels, structure=CONNECTIVITY)
    symbols = []
    for index, (rows, cols) in enumerate(ndimage.find_objects(components), 1):
        box_width, box_height = cols.stop - cols.start, rows.stop - rows.start
        component = components[rows, cols] == index
        if (box_width >= .42 * width and box_height >= .42 * height
                and .68 <= box_width / box_height <= 1.45
                and .10 <= component.mean() <= .65):
            y, x = np.nonzero(component)
            y = (2 * y + 1 - box_height) / box_height
            x = (2 * x + 1 - box_width) / box_width
            radius = np.hypot(x, y)
            angles = np.arctan2(y, x)[(radius >= .6) & (radius <= 1.15)]
            angular_bins = np.histogram(angles, bins=8, range=(-np.pi, np.pi))[0]
            if np.count_nonzero(angular_bins >= .025 * len(x)) < 6:
                continue
            dy, dx = box_height // 4, box_width // 4
            center = red_pixels[rows.start + dy:rows.stop - dy, cols.start + dx:cols.stop - dx]
            name = "红圈斜杠" if center.mean() >= .06 else "红边圆形标志"
            symbols.append(((cols.start, rows.start, cols.stop, rows.stop), name))
    return symbols


def shape_features(red, box):
    crop = red.crop(box)
    pixels = np.asarray(crop, dtype=np.float32)
    low, high = np.percentile(pixels, (18, 93))
    normalized = np.clip((pixels - low) / max(4, high - low), 0, 1)
    small = np.asarray(Image.fromarray(normalized).resize((24, 24), Image.Resampling.BILINEAR))
    small = ndimage.gaussian_filter(small, .85)
    dx, dy = np.gradient(small)
    ratio = np.log(crop.width / crop.height)
    return np.concatenate(([np.sqrt(.06) * ratio], small.ravel() / 24,
                           np.sqrt(2) * dx.ravel() / 24, np.sqrt(2) * dy.ravel() / 24))


def smaller_box_overlap(first, second):
    x0, y0, x1, y1 = first
    a0, b0, a1, b1 = second
    intersection = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    return intersection / min((x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0))


class SymbolDetector:
    def __init__(self, train_dir, annotations_path):
        rows = json.loads((train_dir / "summary.json").read_text(encoding="utf-8"))["samples"]
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))["scenes"]
        features, names = [], []
        for row in rows:
            if row["split"] != "train":
                raise ValueError("符号模板目录须使用训练集")
            items = [item for item in annotations.get(row["uid"], []) if item["text"] in WHITE_SYMBOLS]
            if not items:
                continue
            with Image.open(train_dir / row["directory"] / "sign.png") as image:
                red = image.convert("RGB").getchannel("R")
                for item in items:
                    features.append(shape_features(red, item["bbox_xyxy"]))
                    names.append(item["text"])
        if not features:
            raise ValueError("训练目录中没有可用的符号样本")
        self.features = np.stack(features)
        self.names = names

    def predict(self, image):
        image = image.convert("RGB")
        if min(image.size) < 4:
            return []
        rgb = np.asarray(image, dtype=np.int16)
        red = image.getchannel("R")
        ranked = []
        for box in blue_panel_boxes(image, rgb):
            distances = np.square(self.features - shape_features(red, box)).sum(axis=1)
            best = int(distances.argmin())
            if distances[best] <= .20:
                ranked.append((distances[best], box, self.names[best]))

        symbols = red_ring_symbols(rgb)
        for _, box, name in sorted(ranked):
            if all(smaller_box_overlap(box, kept_box) < .6 for kept_box, _ in symbols):
                symbols.append((box, name))
        return [
            {"id": f"symbol_{index}", "kind": "symbol", "text": name, "bbox_xyxy": list(box)}
            for index, (box, name) in enumerate(sorted(symbols))
        ]


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--train-dir", type=Path, default=root / "vle_batch_train")
    parser.add_argument("--annotations", type=Path, default=root / "vle_manual_symbols.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    detector = SymbolDetector(args.train_dir, args.annotations)
    with Image.open(args.image) as image:
        items = detector.predict(image)
    payload = {"source": "symbol_fallback", "items": items}
    if args.output:
        if args.output.resolve() in {args.image.resolve(), args.annotations.resolve()}:
            parser.error("输出路径应与输入文件不同")
        write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
