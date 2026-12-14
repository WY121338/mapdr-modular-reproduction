"""将 MapDR 标牌与候选整理成 VLE 的输入序列和两阶段监督。"""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from .prepare_vle_data import group_targets
from .vle import CATEGORY_FIELDS, DIRECTIONS, IMAGE_SIZE, MAX_TOKENS, TEXT_ROLES


IGNORE = -100
STC = "[STC]"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_tokenizer(bert_name):
    tokenizer = AutoTokenizer.from_pretrained(bert_name, use_fast=True)
    tokenizer.add_special_tokens({"additional_special_tokens": [STC]})
    return tokenizer


def rand_augment(image):
    magnitude = 0.7
    operations = (
        lambda value: value, ImageOps.autocontrast, ImageOps.equalize,
        lambda value: ImageEnhance.Brightness(value).enhance(1 + random.choice((-1, 1)) * 0.9 * magnitude),
        lambda value: ImageEnhance.Sharpness(value).enhance(1 + random.choice((-1, 1)) * 0.9 * magnitude),
    )
    for operation in random.choices(operations, k=2):
        image = operation(image)
    return image


def image_tensor(image, augment):
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    if augment:
        image = rand_augment(image)
    values = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)
    mean = values.new_tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = values.new_tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    return (values - mean) / std


def encode_sign(tokenizer, image_path, items, augment=False):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    ids, boxes, instances, positions = [tokenizer.cls_token_id], [[0.0] * 4], [-1], [0]
    stc_positions = []
    encoded = tokenizer([item["text"] for item in items], add_special_tokens=False, return_offsets_mapping=True)
    stc_id = tokenizer.convert_tokens_to_ids(STC)
    for index, (item, item_ids, offsets) in enumerate(zip(items, encoded["input_ids"], encoded["offset_mapping"])):
        x0, y0, x1, y1 = item["bbox_xyxy"]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"{image_path} 的候选 {item['id']} 坐标超出范围")
        box = [x0 / width, y0 / height, x1 / width, y1 / height]
        stc_positions.append(len(ids))
        ids.extend([stc_id, *item_ids])
        boxes.extend([box] * (len(item_ids) + 1))
        instances.extend([index] * (len(item_ids) + 1))
        positions.extend([0, *(start + 1 for start, _ in offsets)])
    if len(ids) > MAX_TOKENS or max(positions) >= MAX_TOKENS:
        raise ValueError(f"{image_path} 的文本序列或候选字符位置超过 {MAX_TOKENS} 上限")
    return {
        "images": image_tensor(image, augment),
        "token_ids": torch.tensor(ids, dtype=torch.long),
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "instances": torch.tensor(instances, dtype=torch.long),
        "positions": torch.tensor(positions, dtype=torch.long),
        "valid": torch.ones(len(ids), dtype=torch.bool),
        "stc_positions": torch.tensor(stc_positions, dtype=torch.long),
    }


def collate_inputs(encoded, pad_id):
    inputs = {"images": torch.stack([record["images"] for record in encoded])}
    for field, padding in (("token_ids", pad_id), ("boxes", 0), ("instances", -2),
                           ("positions", 0), ("valid", False), ("stc_positions", 0)):
        inputs[field] = pad_sequence([record[field] for record in encoded], batch_first=True, padding_value=padding)
    return inputs


def normalized_values(value):
    value = unicodedata.normalize("NFKC", value).strip().replace(" ", "").lower()
    if value == "none" or not value:
        return frozenset()
    value = re.sub(r"[–—~～至]", "-", value)
    value = re.sub(r"(?<!\d)(\d):(?=\d{2})", r"0\1:", value)
    return frozenset(part.removesuffix("km/h") for part in re.split(r"[;,、]", value) if part)


def candidate_text_role(item, attributes):
    if item["kind"] != "text":
        return 0
    values = normalized_values(item["text"])
    possible = [index for index, field in enumerate(TEXT_ROLES[1:], 1)
                if values and values <= normalized_values(attributes[field])]
    if len(possible) > 1:
        return IGNORE
    return possible[0] if possible else 0


def read_examples(path, split, stage):
    manifest = load_json(path)
    examples, uids = [], set()
    for scene in manifest["samples"]:
        if scene["split"] != split or scene["uid"] in uids:
            raise ValueError(f"{path} 须只包含 {split} 场景，且场景 UID 唯一")
        uids.add(scene["uid"])
        image_path = path.parent / scene["image_path"]
        items = scene["items"]
        if stage == "cluster":
            if scene["pairs"]:
                examples.append({"image_path": image_path, "items": items, "pairs": scene["pairs"]})
            continue

        regions = load_json(image_path.with_name("rule_regions.json"))
        with Image.open(image_path) as image:
            assignments = group_targets(items, regions, image.size, manifest["min_overlap"])["assignments"]
        groups = defaultdict(list)
        for item in items:
            rule_id = assignments.get(item["id"])
            if rule_id is not None:
                groups[rule_id].append(item)
        for rule_id, group in groups.items():
            attributes = regions[rule_id]["attr_info"]
            examples.append({"image_path": image_path, "items": group, "attributes": attributes})

    if not examples:
        raise ValueError(f"{path} 没有 {stage} 阶段的可用样本")
    return examples, uids


@dataclass
class CollateVLE:
    tokenizer: object
    stage: str
    classes: dict
    augment: bool

    def __call__(self, examples):
        encoded = [encode_sign(self.tokenizer, x["image_path"], x["items"], self.augment) for x in examples]
        inputs = collate_inputs(encoded, self.tokenizer.pad_token_id)
        if self.stage == "cluster":
            count = inputs["stc_positions"].shape[1]
            targets = torch.full((len(examples), count, count), IGNORE, dtype=torch.long)
            for i, example in enumerate(examples):
                indices = {item["id"]: j for j, item in enumerate(example["items"])}
                for pair in example["pairs"]:
                    targets[i, indices[pair["left_id"]], indices[pair["right_id"]]] = pair["target"]
            return inputs, targets

        attributes = [example["attributes"] for example in examples]
        targets = {}
        for field in CATEGORY_FIELDS:
            indices = {value: j for j, value in enumerate(self.classes[field])}
            targets[field] = torch.tensor([indices.get(attr[field], IGNORE) for attr in attributes])
        targets["LaneDirection"] = torch.tensor(
            [[int(direction in attr["LaneDirection"]) for direction in DIRECTIONS] for attr in attributes],
            dtype=torch.float32,
        )
        targets["text_roles"] = pad_sequence([
            torch.tensor([candidate_text_role(item, example["attributes"]) for item in example["items"]])
            for example in examples
        ], batch_first=True, padding_value=IGNORE)
        return inputs, targets
