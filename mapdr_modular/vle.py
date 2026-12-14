"""MapDR §5.1/5.2 与附录 I.2 的 VLE 主干和两个独立任务头。"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from timm import create_model
from transformers import BertConfig, BertModel
from transformers.models.bert.modeling_bert import BertEmbeddings, BertLayer


WIDTH = 768
HEADS = 12
LAYERS = 6
IMAGE_SIZE = 256
MAX_TOKENS = 1000
BERT_NAME = "google-bert/bert-base-chinese"
DEIT_NAME = "deit_base_patch16_224.fb_in1k"
DIRECTIONS = ("None", "Forbidden", "GoStraight", "TurnLeft", "TurnRight", "TurnAround")
TEXT_ROLES = ("None", "EffectiveTime", "LowSpeedLimit", "HighSpeedLimit")
# 论文 Listing 3 的枚举加上 MapDR-mini 实际使用的 0 和 Bus。
RULE_CLASSES = {
    "RuleIndex": ("None", *(str(index) for index in range(11))),
    "LaneType": ("DirectionLane", "BusLane", "EmergencyLane", "MultiLane", "Non-MotorizedLane",
                 "SpeedLimitedLane", "TidalFlowLane", "VariableDirectionLane", "VehicleLane"),
    "AllowedTransport": ("None", "Vehicle", "Non-Motor", "Truck", "Bus"),
    "EffectiveDate": ("None", "WorkDays"),
}
CATEGORY_FIELDS = tuple(RULE_CLASSES)


class FourierEmbedding(nn.Module):
    """论文引用的随机 Fourier 坐标编码。输入坐标按图像宽高归一化。"""

    def __init__(self, coordinates, width=WIDTH):
        super().__init__()
        self.register_buffer("frequencies", torch.randn(coordinates, width // 2))

    def forward(self, coordinates):
        phase = 2 * torch.pi * ((2 * coordinates - 1) @ self.frequencies)
        return torch.cat([phase.sin(), phase.cos()], dim=-1)


def instance_attention_masks(instances, positions, valid, dtype):
    """实例内按候选隔离，实例间在各候选的相同位置交互。

    [CLS] 作为全局 token 双向可见。论文未给出掩码公式和层次顺序，
    同位置的实例间交互沿用 MapTRv2 的分解注意力定义。
    """
    same_instance = instances[:, :, None] == instances[:, None, :]
    same_position = positions[:, :, None] == positions[:, None, :]
    cls = instances == -1
    global_tokens = cls[:, :, None] | cls[:, None, :]

    def additive(allowed):
        allowed = allowed & valid[:, None, :]
        mask = torch.zeros_like(allowed, dtype=dtype)
        return mask.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)

    return additive(same_instance | global_tokens), additive(same_position | global_tokens)


class VLE(nn.Module):
    """全图 ViT-B/16 → 6 层 BERT 文本编码 → 6 层 BERT 跨模态融合。"""

    def __init__(self, vocab_size, pad_token_id):
        super().__init__()
        self.vision = create_model(DEIT_NAME, pretrained=False, img_size=IMAGE_SIZE, num_classes=0)
        config = BertConfig(
            vocab_size=vocab_size, pad_token_id=pad_token_id, hidden_size=WIDTH,
            num_attention_heads=HEADS, intermediate_size=4 * WIDTH, num_hidden_layers=2 * LAYERS,
            max_position_embeddings=MAX_TOKENS,
        )
        config._attn_implementation = "sdpa"
        self.embeddings = BertEmbeddings(config)
        self.layout = FourierEmbedding(4)
        self.text_layers = nn.ModuleList(BertLayer(config, layer_idx=i) for i in range(LAYERS))

        fusion = deepcopy(config)
        fusion.is_decoder = True
        fusion.add_cross_attention = True
        self.fusion_layers = nn.ModuleList(BertLayer(fusion, layer_idx=i) for i in range(LAYERS))
        for module in (self.embeddings, self.text_layers, self.fusion_layers):
            module.apply(self.init_bert_weights)

    @staticmethod
    def init_bert_weights(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    @torch.no_grad()
    def initialize_pretrained(self, bert_name=BERT_NAME):
        deit = create_model(DEIT_NAME, pretrained=True, img_size=IMAGE_SIZE, num_classes=0)
        self.vision.load_state_dict(deit.state_dict())
        del deit
        bert = BertModel.from_pretrained(bert_name, add_pooling_layer=False, use_safetensors=True)
        if (bert.config.hidden_size, bert.config.num_attention_heads, len(bert.encoder.layer)) != (
            WIDTH, HEADS, 2 * LAYERS,
        ):
            raise ValueError("VLE 初始化需要 12 层、12 个注意力头、768 维的 BERT-Base")
        word_weights = bert.embeddings.word_embeddings.weight
        position_weights = bert.embeddings.position_embeddings.weight
        self.embeddings.word_embeddings.weight[:len(word_weights)].copy_(word_weights)
        self.embeddings.position_embeddings.weight[:len(position_weights)].copy_(position_weights)
        self.embeddings.token_type_embeddings.load_state_dict(bert.embeddings.token_type_embeddings.state_dict())
        self.embeddings.LayerNorm.load_state_dict(bert.embeddings.LayerNorm.state_dict())
        for i, layer in enumerate(self.text_layers):
            layer.load_state_dict(bert.encoder.layer[i].state_dict())
        for i, layer in enumerate(self.fusion_layers):
            source = bert.encoder.layer[LAYERS + i]
            layer.attention.load_state_dict(source.attention.state_dict())
            layer.intermediate.load_state_dict(source.intermediate.state_dict())
            layer.output.load_state_dict(source.output.state_dict())

    def forward(self, images, token_ids, boxes, instances, positions, valid, stc_positions):
        vision = self.vision.forward_features(images)
        words = self.embeddings.word_embeddings(token_ids)
        layout = self.layout(boxes).to(words.dtype) * (instances >= 0).unsqueeze(-1)
        text = self.embeddings(inputs_embeds=words + layout, position_ids=positions)
        masks = instance_attention_masks(instances, positions, valid, text.dtype)
        for i, layer in enumerate(self.text_layers):
            text = layer(text, attention_mask=masks[i % 2])[0]
        for i, layer in enumerate(self.fusion_layers):
            text = layer(text, attention_mask=masks[i % 2], encoder_hidden_states=vision)[0]
        stc = text.gather(1, stc_positions.unsqueeze(-1).expand(-1, -1, WIDTH))
        return text[:, 0], stc


class VLEClustering(nn.Module):
    def __init__(self, vocab_size, pad_token_id):
        super().__init__()
        self.vle = VLE(vocab_size, pad_token_id)

    def forward(self, **inputs):
        _, stc = self.vle(**inputs)
        stc = F.normalize(stc.float(), dim=-1)
        return stc @ stc.transpose(1, 2)


class VLEUnderstanding(nn.Module):
    def __init__(self, vocab_size, pad_token_id, classes):
        super().__init__()
        self.vle = VLE(vocab_size, pad_token_id)
        self.categories = nn.ModuleDict({field: nn.Linear(WIDTH, len(classes[field])) for field in CATEGORY_FIELDS})
        self.directions = nn.Linear(WIDTH, len(DIRECTIONS))
        self.text_roles = nn.Linear(WIDTH, len(TEXT_ROLES))

    def forward(self, **inputs):
        cls, stc = self.vle(**inputs)
        output = {field: head(cls) for field, head in self.categories.items()}
        output["LaneDirection"] = self.directions(cls)
        output["text_roles"] = self.text_roles(stc)
        return output
