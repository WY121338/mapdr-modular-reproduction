"""将一条 mini 关联清单记录转换为独立 MEE 的张量。"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.utils.data import Dataset


RULE_FIELDS = ("RuleIndex", "LaneType", "AllowedTransport", "EffectiveDate", "LaneDirection")
IMAGE_SIZE = (1920, 1240)
MAX_VECTORS = 120
MAX_TOKENS = 1000


def project_points(points, intrinsic, pose):
    """沿用官方预处理的 ENU 到图像投影，使用行向量记法。"""
    camera_to_world = Rotation.from_quat(pose["rvec_enu"]).as_matrix()
    camera_points = (np.asarray(points).reshape(-1, 3) - pose["tvec_enu"]) @ camera_to_world
    projected = camera_points @ intrinsic.T
    depth = projected[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = projected[:, :2] / depth[:, None]
    return pixels, depth


def select_frame(data, image_dir):
    """在已有图像中选择完整可见且标牌投影面积最大的帧。"""
    intrinsic = np.asarray(data["camera_intrinsic_matrix"])
    best = None
    max_area = 0
    for image in sorted(image_dir.glob("*.jpg")):
        timestamp = image.stem
        pose = data["camera_pose"].get(timestamp)
        if pose is None:
            continue
        pixels, depth = project_points(data["traffic_board_pose"], intrinsic, pose)
        if not np.all(depth > 0) or not np.isfinite(pixels).all():
            continue
        corners = pixels.astype(int)
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        if np.any(lo < 0) or np.any(hi > IMAGE_SIZE):
            continue
        area = np.prod(hi - lo)
        if area > max_area:
            best = timestamp, pixels
            max_area = area
    if best is None:
        raise ValueError(f"找不到标牌完整可见的帧 {image_dir}")
    return best


def build_map_inputs(data, timestamp, candidate_ids):
    """每条矢量用一个 [VEC] 加其点序列，中心线按清单顺序取代表位置。"""
    intrinsic = np.asarray(data["camera_intrinsic_matrix"])
    pose = data["camera_pose"][timestamp]
    points, types, instances, positions = [], [], [], []
    candidate_positions = {}
    if len(data["vector"]) > MAX_VECTORS:
        raise ValueError(f"地图矢量数量超过 {MAX_VECTORS}")
    for instance, (vec_id, vector) in enumerate(data["vector"].items()):
        pixels, _ = project_points(vector["vec_geo"], intrinsic, pose)
        if not np.isfinite(pixels).all():
            raise ValueError(f"地图矢量 {vec_id} 存在无效投影")
        if vector["type"] == "3":
            candidate_positions[vec_id] = len(points)
        size = 1 + len(pixels)
        points.extend([[0.0, 0.0], *(pixels / IMAGE_SIZE).tolist()])
        types.extend([int(vector["type"])] * size)
        instances.extend([instance] * size)
        positions.extend(range(size))
    if len(points) > MAX_TOKENS:
        raise ValueError(f"点序列超过 {MAX_TOKENS}，需要显式处理长场景")
    if list(candidate_positions) != candidate_ids:
        raise ValueError("地图候选中心线与清单中的 ID 或顺序不一致")
    return {
        "points": torch.tensor(points, dtype=torch.float32),
        "vector_types": torch.tensor(types, dtype=torch.long),
        "instance_ids": torch.tensor(instances, dtype=torch.long),
        "point_positions": torch.tensor(positions, dtype=torch.long),
        "candidate_positions": torch.tensor(list(candidate_positions.values()), dtype=torch.long),
    }


@dataclass
class MEEExample:
    uid: str
    split: str
    timestamp: str
    rule_ids: list[str]
    candidate_ids: list[str]
    inputs: dict[str, torch.Tensor]
    targets: torch.Tensor


class MEEDataset(Dataset):
    """每个样本共享一套场景几何，并包含场景内的所有规则。"""

    def __init__(self, manifest_path, split=None):
        manifest_path = Path(manifest_path).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.root = manifest_path.parent / manifest["dataset_root"]
        scenes = manifest["scenes"]
        self.scenes = [scene for scene in scenes if split is None or scene["split"] == split]
        train_rules = [rule["attr_info"] for scene in scenes if scene["split"] == "train"
                       for rule in scene["rules"]]
        if not train_rules:
            raise ValueError("清单缺少训练规则，无法构建类别词表")
        self.vocab = {}
        for field in RULE_FIELDS:
            values = set()
            for rule in train_rules:
                value = rule[field]
                values.update(value if isinstance(value, list) else [value])
            # 0 用于训练集未出现的类别。
            self.vocab[field] = {value: i for i, value in enumerate(sorted(values), 1)}

    @property
    def rule_vocab_sizes(self):
        return tuple(len(self.vocab[field]) + 1 for field in RULE_FIELDS)

    def __len__(self):
        return len(self.scenes)

    def scene_geometry(self, scene):
        """读取场景地图和牌面位置，供训练或预测规则关联。"""
        data = json.loads((self.root / scene["data_path"]).read_text(encoding="utf-8"))
        timestamp, board_corners = select_frame(data, self.root / scene["image_dir"])
        inputs = build_map_inputs(data, timestamp, scene["candidate_centerline_ids"])
        inputs["board_corners"] = torch.tensor(board_corners / IMAGE_SIZE, dtype=torch.float32)
        return timestamp, inputs

    def encode_rule_attributes(self, attributes):
        fields = [[self.vocab[field].get(rule[field], 0) for field in RULE_FIELDS[:-1]]
                  for rule in attributes]
        direction_vocab = self.vocab["LaneDirection"]
        directions = torch.zeros(len(attributes), len(direction_vocab) + 1)
        for row, rule in enumerate(attributes):
            for direction in rule["LaneDirection"]:
                directions[row, direction_vocab.get(direction, 0)] = 1
        return {"rule_fields": torch.tensor(fields, dtype=torch.long), "rule_directions": directions}

    def __getitem__(self, index):
        scene = self.scenes[index]
        timestamp, inputs = self.scene_geometry(scene)
        rules = scene["rules"]
        inputs.update(self.encode_rule_attributes([rule["attr_info"] for rule in rules]))
        return MEEExample(
            scene["uid"], scene["split"], timestamp, [rule["rule_id"] for rule in rules],
            scene["candidate_centerline_ids"], inputs,
            torch.tensor([rule["targets"] for rule in rules], dtype=torch.float32),
        )
