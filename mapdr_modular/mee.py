"""按 MapDR 论文重建的独立 MEE，可用单场景验证 forward 和 BCE。"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertLayer

from .mee_data import MAX_TOKENS, MAX_VECTORS, MEEDataset
from .vle import HEADS, WIDTH, VLE


class ModularMEE(nn.Module):
    def __init__(self, rule_vocab_sizes):
        super().__init__()
        width = WIDTH
        self.register_buffer("spatial_frequencies", torch.randn(2, width // 2))
        self.types = nn.Embedding(5, width)
        self.instances = nn.Embedding(MAX_VECTORS, width)
        self.positions = nn.Embedding(MAX_TOKENS, width)
        self.vec_marker = nn.Parameter(torch.zeros(width))
        self.field_embeddings = nn.ModuleList(nn.Embedding(size, width) for size in rule_vocab_sizes[:-1])
        self.direction_embedding = nn.Linear(rule_vocab_sizes[-1], width, bias=False)
        self.rule_mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.board_projection = nn.Linear(4 * width, width)
        config = BertConfig(hidden_size=width, num_attention_heads=HEADS, intermediate_size=4 * width)
        config._attn_implementation = "sdpa"
        self.vector_layers = nn.ModuleList(BertLayer(config, layer_idx=i) for i in range(2))
        fusion = BertConfig(hidden_size=width, num_attention_heads=HEADS, intermediate_size=4 * width,
                            is_decoder=True, add_cross_attention=True)
        fusion._attn_implementation = "sdpa"
        self.fusion_layers = nn.ModuleList(BertLayer(fusion, layer_idx=i) for i in range(2))
        self.vector_layers.apply(VLE.init_bert_weights)
        self.fusion_layers.apply(VLE.init_bert_weights)
        self.association_head = nn.Sequential(nn.Linear(width, 256), nn.Linear(256, 1))

    def spatial_embedding(self, points):
        phase = ((2 * points - 1) @ self.spatial_frequencies) * (2 * torch.pi)
        return torch.cat([phase.sin(), phase.cos()], dim=-1)

    def forward(self, *, points, vector_types, instance_ids, point_positions,
                candidate_positions, board_corners, rule_fields, rule_directions):
        """输入单个场景，返回 [规则数, 候选中心线数] 的 logits。"""
        embedded_ids = instance_ids
        if self.training:
            embedded_ids = torch.randperm(MAX_VECTORS, device=instance_ids.device)[instance_ids]
        map_tokens = (
            self.spatial_embedding(points) + self.types(vector_types)
            + self.instances(embedded_ids) + self.positions(point_positions)
            + (point_positions == 0).unsqueeze(-1) * self.vec_marker
        ).unsqueeze(0)
        # PyTorch 的布尔 attention mask 中 True 表示屏蔽；此处没有 padding。
        block_other_vectors = instance_ids[:, None] != instance_ids[None, :]
        block_other_positions = point_positions[:, None] != point_positions[None, :]
        masks = [map_tokens.new_zeros(mask.shape).masked_fill(mask, torch.finfo(map_tokens.dtype).min)[None, None]
                 for mask in (block_other_vectors, block_other_positions)]
        for layer, mask in zip(self.vector_layers, masks):
            map_tokens = layer(map_tokens, attention_mask=mask)[0]

        rule_tokens = self.direction_embedding(rule_directions)
        for column, embedding in enumerate(self.field_embeddings):
            rule_tokens = rule_tokens + embedding(rule_fields[:, column])
        board_feature = self.board_projection(self.spatial_embedding(board_corners).flatten())
        rule_memory = (self.rule_mlp(rule_tokens) + board_feature).unsqueeze(1)

        # 共享场景编码，每条规则作为一次独立的地图融合条件。
        fused = map_tokens.expand(rule_fields.shape[0], -1, -1)
        for layer, mask in zip(self.fusion_layers, masks):
            fused = layer(fused, attention_mask=mask, encoder_hidden_states=rule_memory)[0]
        return self.association_head(fused[:, candidate_positions]).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("mini_associations.json"))
    parser.add_argument("--uid", default="38c846f3de1148d898b44814ee21a590")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    dataset = MEEDataset(args.manifest)
    index = next((i for i, scene in enumerate(dataset.scenes) if scene["uid"] == args.uid), None)
    if index is None:
        parser.error(f"清单中没有场景 {args.uid}")
    sample = dataset[index]
    model = ModularMEE(dataset.rule_vocab_sizes).to(args.device)
    inputs = {name: tensor.to(args.device) for name, tensor in sample.inputs.items()}
    targets = sample.targets.to(args.device)
    logits = model(**inputs)
    loss = F.binary_cross_entropy_with_logits(logits, targets)
    if not torch.isfinite(loss):
        raise RuntimeError("BCE 出现非有限值")
    loss.backward()
    print(f"场景 {sample.uid} ({sample.split})，帧 {sample.timestamp}")
    print(f"规则 ID {sample.rule_ids}，候选中心线 ID {sample.candidate_ids}")
    print(f"logits {list(logits.shape)}，targets {list(targets.shape)}，BCE {loss.item():.6f}")
    print("targets", targets.int().tolist())
    print("初始关联概率", logits.detach().sigmoid().tolist())
    for name, param in (
        ("地图编码", model.vector_layers[0].intermediate.dense.weight),
        ("规则编码", model.rule_mlp[0].weight),
        ("交叉注意力", model.fusion_layers[0].crossattention.self.value.weight),
        ("关联头", model.association_head[-1].weight),
    ):
        if param.grad is None or not torch.isfinite(param.grad).all() or not torch.any(param.grad != 0):
            raise RuntimeError(f"{name} 未得到有效梯度")
        print(f"{name}梯度范数 {param.grad.norm().item():.6g}")


if __name__ == "__main__":
    main()
