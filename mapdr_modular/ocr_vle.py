"""对标牌裁剪图运行文字 OCR，输出 VLE 分组所用的候选项。"""

import argparse
import json
import math
from pathlib import Path


def text_candidates(result, image_size, min_score):
    """把 PaddleOCR 的识别结果转换为裁剪图坐标下的矩形候选框。"""
    width, height = image_size
    items = []
    for text, score, box in zip(
        result["rec_texts"], result["rec_scores"], result["rec_boxes"], strict=True,
    ):
        text = text.strip()
        score = float(score)
        if not text or not math.isfinite(score) or score < min_score:
            continue
        x0, y0, x1, y1 = box
        bbox = [max(0, math.floor(x0)), max(0, math.floor(y0)),
                min(width, math.ceil(x1)), min(height, math.ceil(y1))]
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            continue
        items.append({
            "id": f"text_{len(items)}",
            "kind": "text",
            "text": text,
            "bbox_xyxy": bbox,
            "confidence": score,
        })
    return items


def build_ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        device="cpu",
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def recognize_image(ocr, image_path, output, min_score):
    from PIL import Image

    with Image.open(image_path) as image:
        image_size = image.size
    results = list(ocr.predict(str(image_path)))
    if len(results) != 1:
        raise RuntimeError(f"预期单张图片的识别结果，实际得到 {len(results)} 个")
    items = text_candidates(results[0], image_size, min_score)
    output.write_text(
        json.dumps({"source": "PP-OCRv5_mobile", "items": items}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"保留 {len(items)} 个文字候选，已写入 {output}")
    for item in items:
        print(item["text"], item["bbox_xyxy"], f"{item['confidence']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", help="每张标牌裁剪图需位于独立目录")
    parser.add_argument("--output", type=Path, help="仅单图可指定，默认写入同目录的 ocr_detections.json")
    parser.add_argument("--min-score", type=float, default=0.5, help="保留的最低文字识别置信度")
    args = parser.parse_args()
    if not 0 <= args.min_score <= 1:
        parser.error("--min-score 必须在 [0, 1] 内")
    if args.output and len(args.images) != 1:
        parser.error("仅在处理单张图片时使用 --output")
    outputs = [args.output or path.with_name("ocr_detections.json") for path in args.images]
    input_paths = {path.resolve() for path in args.images}
    output_paths = {path.resolve() for path in outputs}
    if len(output_paths) != len(outputs) or output_paths & input_paths:
        parser.error("输出路径必须各不相同，且不能与输入图片路径相同")
    for image_path in args.images:
        if not image_path.is_file():
            parser.error(f"找不到裁剪图 {image_path}")

    ocr = build_ocr()
    for image_path, output in zip(args.images, outputs):
        recognize_image(ocr, image_path, output, args.min_score)


if __name__ == "__main__":
    main()
