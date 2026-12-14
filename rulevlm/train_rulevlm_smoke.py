"""用 MapDR-mini 验证 RuleVLM SFT 和 adapter 重载。"""

import argparse
import ast
from copy import deepcopy
from dataclasses import dataclass
import gc
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile

from check_single_backward import (
    build_optimizer,
    build_supervised_ids,
    configure_trainable_parameters,
    measure_loss,
    report_gradients,
)


ROOT = Path(__file__).resolve().parent
UID_PATTERN = re.compile(r"<\|extra_0\|>([0-9a-f]{32})<\|extra_1\|>")
IMAGE_PATTERN = re.compile(r"<img>([^<>]+)</img>")


@dataclass(frozen=True)
class Sample:
    uid: str
    prompt: str
    answer: str
    images: tuple


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_qa(qa_dir):
    frames = read_json(qa_dir / "uid2ts.json")
    splits = {}
    seen = set()
    for split in ("train", "val", "test"):
        samples = []
        for row in read_json(qa_dir / f"{split}.json"):
            user, assistant = row["conversations"]
            prompt, answer = user["value"], assistant["value"]
            match = UID_PATTERN.search(prompt)
            images = tuple(Path(image) for image in IMAGE_PATTERN.findall(prompt))
            if (user["from"], assistant["from"]) != ("user", "assistant") or not match or len(images) != 2:
                raise ValueError(f"{split} 的 QA 格式有误：{row['id']}")
            uid = match.group(1)
            if uid in seen or uid not in frames:
                raise ValueError(f"UID 重复或缺少帧时间：{uid}")
            if "<|extra_2|>_<|extra_3|>" not in prompt:
                raise ValueError(f"缺少 RuleVLM 地图标记：{uid}")
            truth = ast.literal_eval(answer)
            if not isinstance(truth, dict) or not truth:
                raise ValueError(f"标注答案须为非空规则字典：{uid}")
            if any(not isinstance(rule, dict) or not isinstance(rule.get("attr_info"), dict)
                   or not isinstance(rule.get("centerline"), list)
                   for rule in truth.values()):
                raise ValueError(f"标注规则须包含 attr_info 和 centerline：{uid}")
            seen.add(uid)
            samples.append(Sample(uid, prompt, answer, images))
        if not samples:
            raise ValueError(f"{split} 没有可用样本")
        splits[split] = samples
    return splits, frames


def check_input_files(samples, model_dir):
    mapdr_dir = Path(read_json(model_dir / "config.json")["mapdr_dir"])
    for sample in samples:
        scene = mapdr_dir / sample.uid
        for path in (*sample.images, scene / "data.json", scene / "label.json"):
            if not path.is_file():
                raise FileNotFoundError(f"场景 {sample.uid} 的输入文件不存在：{path}")


def create_adapter(model_dir, config_dir):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from transformers.dynamic_module_utils import get_cached_module_file

    config = LoraConfig.from_pretrained(str(config_dir), local_files_only=True)
    config.inference_mode = False
    get_cached_module_file(str(model_dir), "xbert.py", local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir), device_map="cuda:0", torch_dtype=torch.bfloat16,
        bf16=True, trust_remote_code=True, local_files_only=True, low_cpu_mem_usage=True,
    )
    model = get_peft_model(base, config)
    base, groups = configure_trainable_parameters(model)
    # 在载入 MEE 或 adapter 张量之前提升精度，避免 BF16 舍入影响训练与重载。
    for members in groups.values():
        for _, param in members:
            param.data = param.data.float()
    return model, base, groups


def configure_runtime(model, base, frames, *, train):
    base.transformer.uid2ts_dict = frames
    if train:
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    else:
        model.requires_grad_(False)


def load_checkpoint(model_dir, checkpoint, frames, *, train):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    model, base, groups = create_adapter(model_dir, checkpoint)
    weights = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
    current = get_peft_model_state_dict(model, save_embedding_layers=False)
    if weights.keys() != current.keys():
        missing = sorted(current.keys() - weights.keys())
        extra = sorted(weights.keys() - current.keys())
        raise ValueError(f"Adapter 张量键不一致。缺少 {missing[:5]}，额外 {extra[:5]}")
    set_peft_model_state_dict(model, weights.copy())
    for name, tensor in get_peft_model_state_dict(model, save_embedding_layers=False).items():
        value = tensor.cpu()
        if not torch.equal(value, weights[name].to(dtype=value.dtype)):
            raise RuntimeError(f"Adapter 张量加载校验失败：{name}")

    configure_runtime(model, base, frames, train=train)
    print(f"Adapter 加载并核对 {len(weights)} 个张量 | {checkpoint}", flush=True)
    return model, base, groups


def initialize_sft(model_dir, config_dir, mee_init, frames):
    import torch

    pretrained = torch.load(mee_init, map_location="cpu", weights_only=True)
    if pretrained.get("format") != "rulevlm_mee_encoders_v1":
        raise ValueError(f"不是 RuleVLM MEE 编码器预训练产物：{mee_init}")
    model, base, groups = create_adapter(model_dir, config_dir)
    mee = base.transformer.mee.modules_to_save["default"]
    encoder_names = ("vector_encoder", "prompt_encoder")
    for name in encoder_names:
        getattr(mee, name).load_state_dict(pretrained[name], strict=True)
    for projection in (mee.vec_linear, mee.rule_linear):
        base._init_weights(projection)
    configure_runtime(model, base, frames, train=True)
    count = sum(len(pretrained[name]) for name in encoder_names)
    print(f"从 Qwen-VL-Chat 基座初始化 | 新 LoRA 配置 {config_dir / 'adapter_config.json'}", flush=True)
    print(f"MEE 严格加载 {count} 个编码器张量 | epoch {pretrained['epoch']} | {mee_init}", flush=True)
    return model, base, groups


def encode_samples(samples, tokenizer, base):
    module = importlib.import_module(base.__class__.__module__)
    encoded = []
    for sample in samples:
        ids, labels, prefix_length = build_supervised_ids(
            tokenizer, module.make_context, sample.prompt, sample.answer,
        )
        encoded.append((ids, labels))
        print(f"{sample.uid} | token {len(ids)} | 监督 token {len(ids) - prefix_length}", flush=True)
    return encoded


def batch_tensors(example):
    import torch

    ids, labels = (torch.tensor([value], dtype=torch.long, device="cuda:0") for value in example)
    return ids, torch.ones_like(ids), labels


def average_loss(model, base, examples):
    model.eval()
    return sum(measure_loss(model, base, *batch_tensors(sample)) for sample in examples) / len(examples)


def train_smoke(args, model_dir, frames, tokenizer, training, validation):
    import torch

    if args.mee_init is None:
        model, base, groups = load_checkpoint(model_dir, args.adapter, frames, train=True)
    else:
        model, base, groups = initialize_sft(model_dir, args.adapter, args.mee_init, frames)
    encoded = encode_samples(training, tokenizer, base)
    probe, = encode_samples([validation], tokenizer, base)
    optimizer = build_optimizer(model, groups, args.learning_rate)
    params = [param for group in optimizer.param_groups for param in group["params"]]
    before = average_loss(model, base, encoded)
    print(f"训练样本初始平均 loss {before:.8f}", flush=True)
    model.train()
    base.transformer.visual.eval()
    rng = random.Random(args.seed)
    order = list(range(len(encoded)))
    cursor = len(order)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        total = 0.0
        for _ in range(args.grad_accum):
            if cursor == len(order):
                rng.shuffle(order)
                cursor = 0
            ids, attention, labels = batch_tensors(encoded[order[cursor]])
            cursor += 1
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=attention, labels=labels,
                             use_cache=False, return_dict=True).loss
            if loss is None or not loss.requires_grad or not torch.isfinite(loss).item():
                raise RuntimeError(f"第 {step} 步 loss 无效")
            total += loss.detach().item()
            (loss / args.grad_accum).backward()
        if step == 1:
            report_gradients(model, groups)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"step {step}/{args.steps} | loss {total / args.grad_accum:.8f} | grad_norm {grad_norm.item():.6g}",
              flush=True)

    peak = torch.cuda.max_memory_allocated() / 2**30
    after = average_loss(model, base, encoded)
    probe_loss = average_loss(model, base, [probe])
    model.peft_config["default"].base_model_name_or_path = "./qwen-vl-chat"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rulevlm_sft_", dir=args.output.parent) as staging:
        model.save_pretrained(staging, safe_serialization=True, save_embedding_layers=False)
        Path(staging).rename(args.output)
    print(f"已保存 {args.output} | 训练平均 loss {before:.8f} -> {after:.8f} | 峰值显存 {peak:.2f} GiB", flush=True)
    return probe, probe_loss


def verify_reload(args, model_dir, frames, tokenizer, validation, probe, previous_loss):
    import torch

    model, base, _ = load_checkpoint(model_dir, args.output, frames, train=False)
    restored_loss = average_loss(model, base, [probe])
    print(f"验证样本 loss | 保存前 {previous_loss:.8f} | 重载后 {restored_loss:.8f}", flush=True)
    config = deepcopy(base.generation_config)
    config.do_sample = False
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        response, _ = base.chat(
            tokenizer, query=validation.prompt, history=None, max_window_size=2048,
            generation_config=config, use_cache=True,
        )
    print(f"验证场景 {validation.uid}\n预测 {response}\n标注 {validation.answer}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapter_weights/checkpoint-2020",
                        help="续训时加载该 adapter；指定 --mee-init 时只读取该目录的 LoRA 配置")
    parser.add_argument("--mee-init", type=Path, help="编码器预训练产物；指定后从基座创建新 LoRA")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/rulevlm_mini_smoke")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--check-data", action="store_true", help="只校验 QA 数据，无需加载模型")
    parser.add_argument("--check-files", action="store_true", help="同时检查配置指向的图片和地图文件")
    args = parser.parse_args()
    args.qa_dir, args.adapter, args.output = (path.resolve() for path in (args.qa_dir, args.adapter, args.output))
    if args.mee_init is not None:
        args.mee_init = args.mee_init.resolve()
    os.chdir(ROOT)  # 官方 MEE 配置中的路径相对于 RuleVLM 目录。
    model_dir = ROOT / "qwen-vl-chat"
    splits, frames = read_qa(args.qa_dir)
    print("QA 划分", {name: len(rows) for name, rows in splits.items()}, flush=True)
    if args.check_files:
        check_input_files([sample for rows in splits.values() for sample in rows], model_dir)
        print("图片、地图和标注文件检查通过", flush=True)
    if args.check_data:
        return
    if not 0 < args.samples <= len(splits["train"]) or min(args.steps, args.grad_accum) <= 0:
        parser.error("样本数、步数和梯度累积须为有效正整数")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate 须为有限正数")
    if args.output.exists():
        parser.error(f"输出目录已存在，请选择新位置：{args.output}")

    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("训练和重载验证需要支持 BF16 的 CUDA GPU")
    torch.manual_seed(args.seed)
    training = random.Random(args.seed).sample(splits["train"], args.samples)
    validation = splits["val"][0]
    check_input_files([*training, validation], model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    probe, loss = train_smoke(args, model_dir, frames, tokenizer, training, validation)
    gc.collect()
    torch.cuda.empty_cache()
    verify_reload(args, model_dir, frames, tokenizer, validation, probe, loss)


if __name__ == "__main__":
    main()
