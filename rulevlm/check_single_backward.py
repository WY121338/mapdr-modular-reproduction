"""单样本 SFT 梯度检查；用于学习，不是作者的官方训练脚本。

复用官方 tokenizer、ChatML 上下文和模型 forward，只监督答案及 im_end。
显式训练活动 MEE 和 Qwen LoRA，冻结其余参数；默认仅检查梯度。
添加 --optimizer-step 可执行一次内存中的 AdamW 更新；始终不保存权重。
使用 --force-first-centerline 0 单独执行贪心解码对照。
再加 --close-first-centerline，可对比强制完整首条关联后的结果。
从 AutoDL 的 RuleVLM 目录运行：
    OMP_NUM_THREADS=1 python -u check_single_backward.py
"""

import argparse
import ast
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import unicodedata


CENTERLINE_FIELD = re.compile(rb"['\"]centerline['\"]\s*:\s*\[([\d,\s]*)\]")


def build_supervised_ids(tokenizer, make_context, prompt, answer):
    """prompt 只作条件；答案与对话结束标记参与 next-token 监督。"""
    _, prefix = make_context(
        tokenizer,
        query=prompt,
        history=[],
        system="You are a helpful assistant.x",  # 与官方 chat() 默认值一致。
        max_window_size=2048,
        chat_format="chatml",
    )
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    if not prefix or not answer_ids:
        raise ValueError("prompt 或答案编码为空。")
    targets = answer_ids + [tokenizer.im_end_id]
    input_ids = prefix + targets
    labels = [-100] * len(prefix) + targets
    if len(input_ids) > 2048:
        raise ValueError("样本超过 2048 token；本检查不截断多模态区间。")
    return input_ids, labels, len(prefix)


def configure_trainable_parameters(model):
    """设置本次实验的训练范围，不推断原作者的 requires_grad 设置。"""
    model.requires_grad_(False)
    base = model.get_base_model()
    wrapper = base.transformer.mee
    if not hasattr(wrapper, "modules_to_save") or "default" not in wrapper.modules_to_save:
        raise RuntimeError("未找到 PEFT 活动 MEE：modules_to_save.default。")
    mee = wrapper.modules_to_save["default"]
    mee.requires_grad_(True)

    groups = {}
    for part in ("vector_encoder", "prompt_encoder", "vec_linear", "rule_linear"):
        groups[f"MEE.{part}"] = [
            (f"transformer.mee.modules_to_save.default.{part}.{name}", p)
            for name, p in getattr(mee, part).named_parameters()
        ]
    groups["Qwen.LoRA"] = []
    for name, p in base.named_parameters():
        is_lora = ".lora_A.default." in name or ".lora_B.default." in name
        if name.startswith("transformer.h.") and is_lora:
            p.requires_grad_(True)
            groups["Qwen.LoRA"].append((name, p))
    if not groups["Qwen.LoRA"]:
        raise RuntimeError("未找到 Qwen Transformer 层的 default LoRA 参数。")

    expected = {id(p) for params in groups.values() for _, p in params}
    actual = {id(p) for p in model.parameters() if p.requires_grad}
    if actual != expected:
        raise RuntimeError("可训练参数集合与本次实验声明的集合不一致。")
    return base, groups


def report_gradients(model, groups):
    """分别检查梯度存在、非零、有限；不要求每个声明可训练的参数均被使用。"""
    import torch

    passed = True
    for group, params in groups.items():
        connected = [(name, p) for name, p in params if p.grad is not None]
        if not connected:
            print(f"[FAIL] {group}: 所有参数 grad=None", flush=True)
            passed = False
            continue
        norms = torch.stack([p.grad.detach().float().norm() for _, p in connected])
        finite = bool(torch.isfinite(norms).all().item())
        nonzero = int((norms > 0).sum().item())
        norm = float(norms.norm().item())
        ok = finite and nonzero > 0
        passed = passed and ok
        print(
            f"[{'PASS' if ok else 'FAIL'}] {group}: "
            f"tensors={len(params)}, grad_present={len(connected)}, "
            f"grad_none={len(params) - len(connected)}, "
            f"grad_nonzero={nonzero}, finite={finite}, grad_norm={norm:.6g}",
            flush=True,
        )
        representative = int(norms.argmax().item()) if finite else 0
        print(f"  梯度示例: {connected[representative][0]}", flush=True)

    unexpected = [
        name for name, p in model.named_parameters()
        if not p.requires_grad and p.grad is not None
    ]
    print(f"冻结参数出现梯度的张量数: {len(unexpected)}", flush=True)
    if unexpected:
        print(unexpected[:5], flush=True)
        passed = False
    if not passed:
        raise RuntimeError("梯度检查未通过，请保留完整终端输出。")


def build_optimizer(model, groups, learning_rate):
    """在 forward 之前将可训练参数转 FP32，避免小更新被 BF16 舍入。"""
    import torch

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning-rate 必须为有限正数。")
    params = [p for members in groups.values() for _, p in members]
    ids = [id(p) for p in params]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise RuntimeError("优化器必须且只能包含全部可训练参数，且不能重复。")
    if any(p.grad is not None for p in params):
        raise RuntimeError("请在 forward/backward 之前创建优化器。")
    for p in params:
        p.data = p.data.float()
    return torch.optim.AdamW(
        [{"params": [p for _, p in members], "name": name}
         for name, members in groups.items()],
        lr=learning_rate, weight_decay=0.0, foreach=False,
    )


def frozen_parameter_fingerprints(model):
    """逐张量检查全部冻结参数的原始字节，不保留整份大模型 CPU 副本。"""
    import torch

    fingerprints = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            raw = p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            fingerprints[name] = (
                str(p.dtype), tuple(p.shape), hashlib.sha256(memoryview(raw)).digest(),
            )
    return fingerprints


def check_optimizer_step(model, optimizer, groups):
    """执行一次 step，并核对可训练参数的数值变化及冻结参数的完整指纹。"""
    import torch

    ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise RuntimeError("optimizer.step 前发现优化器参数范围异常。")
    print("记录可训练参数的 CPU 快照及全部冻结参数的 SHA256 指纹...", flush=True)
    before = {
        name: p.detach().to(device="cpu", copy=True)
        for members in groups.values() for name, p in members
    }
    frozen_before = frozen_parameter_fingerprints(model)

    print("执行一次 optimizer.step()...", flush=True)
    optimizer.step()

    passed = True
    for group, members in groups.items():
        changed = 0
        max_delta = 0.0
        finite = True
        for name, p in members:
            current = p.detach().cpu()
            finite = finite and bool(torch.isfinite(current).all().item())
            if not torch.equal(current, before[name]):
                changed += 1
                max_delta = max(max_delta, (current - before[name]).abs().max().item())
        ok = finite and changed > 0
        passed = passed and ok
        print(
            f"[{'PASS' if ok else 'FAIL'}] 参数更新 {group}: "
            f"changed={changed}/{len(members)}, finite={finite}, "
            f"max_abs_delta={max_delta:.9g}", flush=True,
        )
    frozen_after = frozen_parameter_fingerprints(model)
    changed_frozen = [
        name for name in frozen_before.keys() | frozen_after.keys()
        if frozen_before.get(name) != frozen_after.get(name)
    ]
    print(
        f"冻结参数完整指纹检查: tensors={len(frozen_before)}, "
        f"changed={len(changed_frozen)}", flush=True,
    )
    if changed_frozen:
        print(changed_frozen[:5], flush=True)
    if not passed or changed_frozen:
        raise RuntimeError("参数更新检查未通过，请保留完整终端输出。")


def answer_token_tags(tokenizer, answer, answer_ids):
    """用 Qwen 的原始 token 字节定位中心线数字，支持跨 token 的数字。"""
    answer_bytes = unicodedata.normalize("NFC", answer).encode("utf-8")
    pieces = [tokenizer.decoder[token_id] for token_id in answer_ids[:-1]]
    if any(not isinstance(piece, bytes) for piece in pieces) or b"".join(pieces) != answer_bytes:
        raise ValueError("无法按字节对齐答案，无法标注中心线数字。")

    spans = []
    for number, field in enumerate(CENTERLINE_FIELD.finditer(answer_bytes), 1):
        for value in re.finditer(rb"\d+", field.group(1)):
            start = field.start(1)
            tag = f"centerline[{number}]={value.group().decode()}"
            spans.append((start + value.start(), start + value.end(), tag))

    tags = []
    offset = 0
    for piece in pieces:
        end = offset + len(piece)
        tags.append(", ".join(tag for lo, hi, tag in spans if offset < hi and end > lo))
        offset = end
    return tags + [""]  # im_end 不属于中心线字段。


def supervised_token_scores(logits, labels):
    """按官方 next-token 移位对齐，返回单样本每个监督位置的分数。"""
    import torch

    shifted_labels = labels[0, 1:]
    positions = torch.where(shifted_labels != -100)[0]
    scores = []
    for indices in positions.split(32):
        # 每次只把 32 个答案位置的词表 logits 转为 FP32。
        log_probs = logits[0, indices].float().log_softmax(dim=-1)
        targets = shifted_labels[indices, None]
        nll = -log_probs.gather(1, targets).squeeze(1)
        top_logprob, top_id = log_probs.max(dim=-1)
        scores.extend(zip(nll.tolist(), top_id.tolist(), top_logprob.exp().tolist()))
    return scores


def report_token_scores(tokenizer, answer, answer_ids, before, after=None):
    tags = answer_token_tags(tokenizer, answer, answer_ids)
    if len(before) != len(answer_ids) or (after is not None and len(after) != len(before)):
        raise ValueError("逐 token 分数数量与监督答案长度不一致。")

    def token_text(token_id):
        token = tokenizer.decoder.get(token_id, f"<id={token_id}>")
        return repr(token.decode("utf-8", errors="backslashreplace") if isinstance(token, bytes) else token)

    def describe(score):
        nll, top_id, top_prob = score
        return f"NLL={nll:.7g}, P(GT)={math.exp(-nll):.7g}, top1={token_text(top_id)}, P(top1)={top_prob:.7g}"

    def show(i):
        tag = f" {tags[i]}" if tags[i] else ""
        row = f"  答案位置={i + 1}{tag} GT={token_text(answer_ids[i])} | 更新前 {describe(before[i])}"
        if after is not None:
            row += f" | 更新后 {describe(after[i])} | ΔNLL={after[i][0] - before[i][0]:+.7g}"
        context = tokenizer.decode(answer_ids[max(0, i - 8):i + 5])
        print(f"{row} | 上下文={context!r}", flush=True)

    print("逐 token 诊断（teacher forcing，全词表概率，答案位置从 1 开始）", flush=True)
    print("中心线数字所在 token（编号按 centerline 字段在答案中的出现次序）", flush=True)
    for i, tag in enumerate(tags):
        if tag:
            show(i)
    print("更新前 NLL 最高的 8 个 token", flush=True)
    for i in sorted(range(len(before)), key=lambda i: before[i][0], reverse=True)[:8]:
        show(i)

    for label, selected in (("中心线数字", True), ("其余答案", False)):
        indices = [i for i, tag in enumerate(tags) if bool(tag) == selected]
        old_sum = sum(before[i][0] for i in indices)
        row = f"{label}: tokens={len(indices)}, sum_NLL_before={old_sum:.9g}"
        if after is not None:
            new_sum = sum(after[i][0] for i in indices)
            row += (f", sum_NLL_after={new_sum:.9g}, "
                    f"对整体平均 loss 的变化贡献={(new_sum - old_sum) / len(before):+.9g}")
        print(row, flush=True)
    if after is not None:
        print("NLL 上升最多的 token（最多 8 个）", flush=True)
        increases = [i for i in range(len(before)) if after[i][0] > before[i][0]]
        for i in sorted(increases, key=lambda i: after[i][0] - before[i][0], reverse=True)[:8]:
            show(i)


def measure_loss(model, base, input_ids, attention_mask, labels, *, token_scores=None):
    """前后对照使用同一路径；保留既定 dropout 状态，暂时禁用 checkpoint。"""
    import torch

    checkpointing = base.transformer.gradient_checkpointing
    base.transformer.gradient_checkpointing = False
    try:
        with torch.no_grad(), torch.autocast(
            device_type=input_ids.device.type, dtype=torch.bfloat16,
        ):
            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask,
                labels=labels, use_cache=False, return_dict=True,
            )
            value = outputs.loss.item()
            if token_scores is not None:
                token_scores.extend(supervised_token_scores(outputs.logits, labels))
    finally:
        base.transformer.gradient_checkpointing = checkpointing
    if not math.isfinite(value):
        raise RuntimeError(f"对照 loss 非有限值：{value}")
    return value


def first_centerline_position(tokenizer, generated_ids):
    """定位实际生成的第一个中心线数字，要求该数字单独占据一个 token。"""
    pieces = [tokenizer.decoder.get(token_id) for token_id in generated_ids]
    if any(not isinstance(piece, bytes) for piece in pieces):
        raise ValueError("基线答案含未识别或额外的特殊 token，无法按字节定位。")
    field = CENTERLINE_FIELD.search(b"".join(pieces))
    digit = re.search(rb"\d+", field.group(1)) if field else None
    if digit is None:
        raise ValueError("基线的首个 centerline 缺失或为空，无法做单数字干预。")
    start = field.start(1) + digit.start()
    offset = 0
    for position, piece in enumerate(pieces):
        if offset <= start < offset + len(piece):
            if offset != start or piece != digit.group() or len(piece) != 1:
                raise ValueError("基线首个中心线编号不是独立的单个数字 token。")
            return position
        offset += len(piece)
    raise ValueError("无法定位基线中的中心线数字。")


def first_centerline_rule_tokens(tokenizer, answer, digit):
    """提取标注中从单数字到第一条规则闭合的 token，排除后续规则内容。"""
    ids = tokenizer.encode(answer, add_special_tokens=False)
    position = first_centerline_position(tokenizer, ids)
    if tokenizer.decoder[ids[position]] != str(digit).encode():
        raise ValueError("指定数字与标注中的首个中心线编号不同。")
    closing = b""
    for end in range(position + 1, len(ids)):
        closing += tokenizer.decoder[ids[end]]
        if b"}" not in closing:
            continue
        if not re.fullmatch(rb"\s*\]\s*\}[\s},]*", closing):
            raise ValueError("首条标注不是独立的单车道列表，或闭合 token 含后续规则内容。")
        return ids[position:end + 1]
    raise ValueError("无法定位首条标注的闭合 token。")


class ForceTokensAtStep:
    """只在连续的指定步骤覆盖 token 分数。"""

    def __init__(self, prefix_length, token_ids):
        self.prefix_length = prefix_length
        self.token_ids = token_ids

    def __call__(self, input_ids, scores):
        offset = input_ids.shape[1] - self.prefix_length
        if not 0 <= offset < len(self.token_ids):
            return scores
        forced_scores = scores.new_full(scores.shape, -math.inf)
        forced_scores[:, self.token_ids[offset]] = 0
        return forced_scores


def compare_centerline_generations(model, tokenizer, prompt, answer, forced_digit, *, close_rule=False):
    import torch
    from transformers import LogitsProcessorList

    def parse_rules(text):
        try:
            rules = json.loads(text)
        except json.JSONDecodeError:
            rules = ast.literal_eval(text)
        if not isinstance(rules, dict) or any(
            not isinstance(rule, dict) or not isinstance(rule.get("centerline"), list)
            for rule in rules.values()
        ):
            raise ValueError("回答无法解析为带 centerline 列表的规则字典。")
        return {str(key): rule["centerline"] for key, rule in rules.items()}

    model.eval()
    base = model.get_base_model()
    module = importlib.import_module(base.__class__.__module__)
    _, prefix = module.make_context(
        tokenizer, query=prompt, history=[], system="You are a helpful assistant.x",
        max_window_size=2048, chat_format="chatml",
    )
    input_ids = torch.tensor([prefix], dtype=torch.long, device=base.device)
    config = deepcopy(base.generation_config)
    config.do_sample = False
    config.num_beams = 1
    config.num_return_sequences = 1
    config.top_p = 1.0
    config.top_k = 50
    config.use_cache = True
    stop_words = module.get_stop_words_ids("chatml", tokenizer)
    stop_ids = {tokenizer.im_start_id, tokenizer.im_end_id, tokenizer.eod_id}

    def generate(processors=None):
        with torch.no_grad():
            sequences = base.generate(
                input_ids, generation_config=config, stop_words_ids=stop_words,
                logits_processor=processors, return_dict_in_generate=False,
            )
        ids = sequences[0, len(prefix):].tolist()
        stop = next((i for i, token_id in enumerate(ids) if token_id in stop_ids), len(ids))
        return ids[:stop]

    gt = parse_rules(answer)
    rule_tokens = first_centerline_rule_tokens(tokenizer, answer, forced_digit) if close_rule else None
    print(f"贪心解码对照，目标首个中心线数字={forced_digit}", flush=True)
    baseline_ids = generate()
    baseline_text = tokenizer.decode(baseline_ids).strip()
    print(f"贪心基线: {baseline_text}", flush=True)
    position = first_centerline_position(tokenizer, baseline_ids)
    baseline = parse_rules(baseline_text)
    digit_ids = tokenizer.encode(str(forced_digit), add_special_tokens=False)
    if len(digit_ids) != 1 or tokenizer.decoder[digit_ids[0]] != str(forced_digit).encode():
        raise ValueError("指定数字不能独立编码为一个 token。")
    forced_id = digit_ids[0]
    before_digit = tokenizer.decode([baseline_ids[position]])
    print(f"干预位置（答案 token 从 1 计数）: {position + 1}, {before_digit} → {forced_digit}", flush=True)

    def intervene(token_ids, label):
        processor = ForceTokensAtStep(len(prefix) + position, token_ids)
        generated_ids = generate(LogitsProcessorList([processor]))
        generated_text = tokenizer.decode(generated_ids).strip()
        print(f"{label}: {generated_text}", flush=True)
        if (generated_ids[:position] != baseline_ids[:position]
                or generated_ids[position:position + len(token_ids)] != token_ids):
            raise RuntimeError(f"{label}的干预前缀或强制 token 与预期不符。")
        stop = position + len(token_ids)
        print(
            f"{label}前缀核对通过: 干预前的 {position} 个答案 token 逐一相同，"
            f"强制位置 {position + 1}–{stop}，第 {stop + 1} 个 token 恢复贪心", flush=True,
        )
        return parse_rules(generated_text)

    if baseline_ids[position] == forced_id:
        print("贪心基线已经生成目标数字，本次没有形成首个编号的对照。", flush=True)
        if rule_tokens is None:
            return
        forced = baseline
    else:
        forced = intervene([forced_id], "单 token 干预")

    headers = ["GT中心线", "贪心基线", "单 token 干预"]
    results = [gt, baseline, forced]
    if rule_tokens is not None:
        print(f"完整关联干预使用的 token: {[tokenizer.decoder[i] for i in rule_tokens]}", flush=True)
        closed = intervene(rule_tokens, "完整关联干预")
        if next(iter(closed.items()), None) != (next(iter(baseline)), [forced_digit]):
            raise RuntimeError("完整关联干预后，第一条规则与目标列表不一致。")
        headers.append("完整关联干预")
        results.append(closed)
    print("规则 | " + " | ".join(headers), flush=True)
    for rule in dict.fromkeys(key for result in results for key in result):
        print(" | ".join([rule, *(str(result.get(rule)) for result in results)]), flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qa-dir", type=Path,
        default=root.parents[1] / "data" / "qa_mini_smoke",
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--list-parameters", action="store_true")
    parser.add_argument("--optimizer-step", action="store_true",
                        help="执行一次 AdamW 更新并比较参数与 loss；不保存权重")
    parser.add_argument("--token-diagnostics", action="store_true",
                        help="查看答案 token 的损失与中心线数字概率；可结合单步更新对比")
    parser.add_argument("--force-first-centerline", type=int, choices=range(10),
                        help="对比贪心基线与仅强制首个中心线数字的生成结果")
    parser.add_argument("--close-first-centerline", action="store_true",
                        help="增加一组干预，强制首条中心线列表完整闭合")
    parser.add_argument("--learning-rate", type=float, default=1e-6,
                        help="单步机制验证的学习率，默认 1e-6，并非官方训练配置")
    args = parser.parse_args()
    compare_generation = args.force_first_centerline is not None
    if args.close_first_centerline and not compare_generation:
        parser.error("--close-first-centerline 需要搭配 --force-first-centerline。")
    if compare_generation and (args.optimizer_step or args.token_diagnostics or args.list_parameters):
        parser.error("--force-first-centerline 请单独运行，可搭配 --qa-dir 和 --sample-index。")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate 必须为有限正数。")
    qa_dir = args.qa_dir.resolve()
    os.chdir(root)  # 官方模型中的 mee.yaml、bert_config 使用相对路径。

    import torch
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_cached_module_file

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("请在 AutoDL 的 BF16 GPU 模式运行本检查。")
    torch.manual_seed(1234)
    rows = json.loads((qa_dir / "test.json").read_text(encoding="utf-8"))
    if not 0 <= args.sample_index < len(rows):
        raise ValueError("sample-index 不在测试数据范围内。")
    row = rows[args.sample_index]
    prompt = row["conversations"][0]["value"]
    answer = row["conversations"][1]["value"]
    uid = re.search(r"<\|extra_0\|>(.*?)<\|extra_1\|>", prompt)
    if uid is None:
        raise ValueError("prompt 中缺少场景 UID。")
    uid = uid.group(1)
    uid2ts = json.loads((qa_dir / "uid2ts.json").read_text(encoding="utf-8"))
    if uid not in uid2ts:
        raise ValueError(f"uid2ts.json 缺少场景 {uid}。")
    model_dir = root / "qwen-vl-chat"
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    scene_dir = Path(config["mapdr_dir"]) / uid
    required = [scene_dir / "data.json", scene_dir / "label.json"]
    required += [Path(p) for p in re.findall(r"<img>(.*?)</img>", prompt)]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"输入文件不存在，请核对服务器配置：{path}")
    print(f"样本: {uid}; GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # 为 Transformers 4.42 的本地动态模块缓存补齐间接依赖。
    get_cached_module_file(str(model_dir), "xbert.py", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True,
    )
    model = AutoPeftModelForCausalLM.from_pretrained(
        str(root / "adapter_weights" / "checkpoint-2020"),
        is_trainable=not compare_generation,
        device_map="cuda:0",
        torch_dtype=torch.bfloat16,
        bf16=True,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    if compare_generation:
        model.get_base_model().transformer.uid2ts_dict = uid2ts
        compare_centerline_generations(
            model, tokenizer, prompt, answer, args.force_first_centerline,
            close_rule=args.close_first_centerline,
        )
        return
    base, trainable_groups = configure_trainable_parameters(model)
    optimizer = None
    if args.optimizer_step:
        optimizer = build_optimizer(model, trainable_groups, args.learning_rate)
    base.transformer.uid2ts_dict = uid2ts
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    model.train()
    base.transformer.visual.eval()
    if optimizer is not None:
        # 保留父模块 train 模式以使用 checkpoint；两次 loss 均关闭 dropout。
        for child in model.modules():
            if isinstance(child, torch.nn.Dropout):
                child.eval()
        optimizer.zero_grad(set_to_none=True)
        print(
            f"单步对照: AdamW, lr={args.learning_rate:g}, weight_decay=0; "
            "可训练参数 FP32、前向 BF16 autocast、dropout 关闭。", flush=True,
        )
    else:
        model.zero_grad(set_to_none=True)

    module = importlib.import_module(base.__class__.__module__)
    ids, target_ids, prefix_length = build_supervised_ids(
        tokenizer, module.make_context, prompt, answer,
    )
    input_ids = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    labels = torch.tensor([target_ids], dtype=torch.long, device="cuda:0")
    attention_mask = torch.ones_like(input_ids)
    print(
        f"Token: total={len(ids)}, ignored_prompt={prefix_length}, "
        f"supervised_answer_with_im_end={len(ids) - prefix_length}", flush=True,
    )
    print("监督内容:", tokenizer.decode(ids[prefix_length:]), flush=True)
    for group, params in trainable_groups.items():
        print(
            f"可训练 {group}: tensors={len(params)}, "
            f"parameters={sum(p.numel() for _, p in params):,}", flush=True,
        )
        if args.list_parameters:
            for name, p in params:
                print(f"  {name}: shape={tuple(p.shape)}, dtype={p.dtype}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    scores_before = [] if args.token_diagnostics else None
    if optimizer is not None:
        print("未更新参数，使用统一测量路径连续计算两次 loss...", flush=True)
    if optimizer is not None or scores_before is not None:
        loss_before = measure_loss(
            model, base, input_ids, attention_mask, labels, token_scores=scores_before,
        )
    if optimizer is not None:
        control_repeat = measure_loss(model, base, input_ids, attention_mask, labels)
        print(
            f"no_step_loss_1={loss_before:.9g}, no_step_loss_2={control_repeat:.9g}, "
            f"no_step_delta={control_repeat - loss_before:+.9g}", flush=True,
        )
        if control_repeat != loss_before:
            print("说明：无参数更新时 loss 已有波动，需结合该波动解释更新结果。", flush=True)
    elif scores_before is not None:
        report_token_scores(tokenizer, answer, ids[prefix_length:], scores_before)
    print("开始带 labels 的 forward...", flush=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            return_dict=True,
        )
        loss = outputs.loss
    if loss is None or not loss.requires_grad or not torch.isfinite(loss).item():
        raise RuntimeError(f"loss 无效或没有梯度路径：{loss}")
    print(f"loss={loss.item():.6f}; requires_grad={loss.requires_grad}", flush=True)

    print("开始 loss.backward()...", flush=True)
    loss.backward()
    report_gradients(model, trainable_groups)
    if optimizer is not None:
        print(
            f"loss_train_before={loss.detach().item():.9g}, "
            f"loss_measure_before={loss_before:.9g}", flush=True,
        )
        del outputs  # 释放首次 forward 的完整词表 logits。
        check_optimizer_step(model, optimizer, trainable_groups)
        optimizer.zero_grad(set_to_none=True)

        print("使用与更新前完全相同的测量函数重新计算 loss...", flush=True)
        scores_after = [] if args.token_diagnostics else None
        loss_after = measure_loss(
            model, base, input_ids, attention_mask, labels, token_scores=scores_after,
        )
        print(
            f"loss_before={loss_before:.9g}, loss_after={loss_after:.9g}, "
            f"delta={loss_after - loss_before:+.9g}", flush=True,
        )
        if loss_after >= loss_before:
            print("说明：单步 loss 未下降；参数更新有效性与 loss 下降分别判读。", flush=True)
        if scores_after is not None:
            report_token_scores(tokenizer, answer, ids[prefix_length:], scores_before, scores_after)
    print(f"峰值显存: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    if optimizer is not None:
        print("检查通过：已执行一次内存中的参数更新；冻结参数指纹一致；未保存权重。", flush=True)
    else:
        print("检查通过：各参数组有非零且有限的梯度；未执行参数更新或保存。", flush=True)


if __name__ == "__main__":
    main()
