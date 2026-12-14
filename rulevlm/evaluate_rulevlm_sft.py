"""用相同的贪心解码设置评估一个或多个 RuleVLM adapter。"""

import argparse
import ast
from collections import Counter
from copy import deepcopy
import gc
import json
import os
from pathlib import Path

from train_rulevlm_smoke import ROOT, check_input_files, load_checkpoint, read_qa


def parse_rules(text):
    try:
        rules = json.loads(text)
    except json.JSONDecodeError:
        rules = ast.literal_eval(text)
    if not isinstance(rules, dict):
        raise ValueError("输出须为规则字典")
    for rule in rules.values():
        if not isinstance(rule, dict):
            raise ValueError("每条规则须为字典")
        attrs, lanes = rule.get("attr_info"), rule.get("centerline")
        if not isinstance(attrs, dict) or not isinstance(lanes, list):
            raise ValueError("每条规则须包含 attr_info 字典和 centerline 列表")
        for field, value in attrs.items():
            if not isinstance(field, str):
                raise ValueError("属性名须为字符串")
            if field == "LaneDirection":
                if not isinstance(value, list) or not all(isinstance(direction, str) for direction in value):
                    raise ValueError("LaneDirection 须为字符串列表")
            elif not isinstance(value, str):
                raise ValueError(f"{field} 须为字符串")
        if any(type(lane) is not int or lane < 0 for lane in lanes):
            raise ValueError("centerline 须包含非负整数编号")
    return rules


def count_keys(rules):
    rule_keys, edge_keys = Counter(), Counter()
    for rule in rules.values():
        attrs = dict(rule["attr_info"])
        if "LaneDirection" in attrs:
            attrs["LaneDirection"] = sorted(attrs["LaneDirection"])
        key = json.dumps(attrs, ensure_ascii=False, sort_keys=True)
        rule_keys[key] += 1
        edge_keys.update((key, lane) for lane in rule["centerline"])
    return {"RE": rule_keys, "Overall": edge_keys}


def count_matches(prediction, truth):
    predicted = count_keys(prediction)
    expected = count_keys(truth)
    counts = {}
    for name in expected:
        matches = sum((predicted[name] & expected[name]).values())
        counts[name] = {
            "tp": matches,
            "fp": sum(predicted[name].values()) - matches,
            "fn": sum(expected[name].values()) - matches,
        }
    return counts


def score_response(response, truth):
    try:
        prediction = parse_rules(response)
        error = None
    except (SyntaxError, ValueError) as exc:
        prediction, error = {}, str(exc)
    return {
        "parse_ok": error is None,
        "parse_error": error,
        "prediction": prediction,
        "counts": count_matches(prediction, truth),
    }


def summarize(samples):
    result = {"parse_ok": sum(row["parse_ok"] for row in samples), "scenes": len(samples)}
    for name in ("RE", "Overall"):
        totals = Counter()
        for row in samples:
            totals.update(row["counts"][name])
        tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
        result[name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        }
    return result


def evaluate_checkpoint(checkpoint, model_dir, frames, tokenizer, samples, max_new_tokens):
    import torch

    model, base, _ = load_checkpoint(model_dir, checkpoint, frames, train=False)
    model.eval()
    config = deepcopy(base.generation_config)
    config.do_sample = False
    config.top_p = 1.0
    config.top_k = 50
    config.max_new_tokens = max_new_tokens
    results = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for index, sample in enumerate(samples, start=1):
            truth = parse_rules(sample.answer)
            response, _ = base.chat(
                tokenizer, query=sample.prompt, history=None, max_window_size=2048,
                generation_config=config, use_cache=True,
            )
            row = score_response(response, truth)
            results.append({"uid": sample.uid, "response": response, "ground_truth": truth, **row})
            print(f"{checkpoint.name} | {index}/{len(samples)} | {sample.uid} | "
                  f"可解析={row['parse_ok']} | RE={row['counts']['RE']['tp']} | "
                  f"Overall={row['counts']['Overall']['tp']}", flush=True)
    metrics = summarize(results)
    print(f"{checkpoint.name} | 可解析 {metrics['parse_ok']}/{metrics['scenes']}", flush=True)
    for name in ("RE", "Overall"):
        m = metrics[name]
        print(f"{name} | TP={m['tp']} FP={m['fp']} FN={m['fn']} | "
              f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}", flush=True)
    return {"checkpoint": str(checkpoint), "metrics": metrics, "samples": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, action="append", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("max-new-tokens 须为正整数")
    qa_dir, output = args.qa_dir.resolve(), args.output.resolve()
    checkpoints = [checkpoint.resolve() for checkpoint in args.adapter]
    if output.exists():
        parser.error(f"输出文件已存在，请选择新位置：{output}")
    os.chdir(ROOT)
    model_dir = ROOT / "qwen-vl-chat"
    splits, frames = read_qa(qa_dir)
    samples = splits[args.split]
    check_input_files(samples, model_dir)
    for sample in samples:
        parse_rules(sample.answer)

    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("评估需要支持 BF16 的 CUDA GPU")
    torch.manual_seed(1234)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    reports = []
    for checkpoint in checkpoints:
        reports.append(evaluate_checkpoint(checkpoint, model_dir, frames, tokenizer, samples, args.max_new_tokens))
        gc.collect()
        torch.cuda.empty_cache()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump({
            "split": args.split,
            "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
            "adapters": reports,
        }, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"已写入 {output}", flush=True)


if __name__ == "__main__":
    main()
