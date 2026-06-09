#!/usr/bin/env python3
"""HF-v2-mini 实验：在 smoke_500_v2.jsonl 上抽 100 条（每类 20 条），用 Qwen2.5-7B 测试。

关键优化：
- full_context / sliding_window / phoenix_no_rehydrate 不依赖 top_k → 只跑一次并缓存
- phoenix_rehydrate_sim 依赖 top_k → 对每个 top_k 分别跑
- 输出带新检索字段的 CSV

输出：
  outputs/predictions/smoke_v2_mini_hf.csv
  outputs/metrics/smoke_v2_mini_hf.csv
  outputs/metrics/smoke_v2_mini_hf_analysis.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import data_gen, methods, metrics, tokenization  # noqa: E402
from phoenixkv_smoke.config_io import Config, set_seed  # noqa: E402
from phoenixkv_smoke.model_backend import get_backend  # noqa: E402
from phoenixkv_smoke.run_experiment import METRIC_FIELDS, PRED_FIELDS  # noqa: E402


def _subsample_v2(samples: list[dict], per_type: int, seed: int) -> list[dict]:
    """从 v2 数据集中按 anchor_type 均匀抽取 per_type 条。"""
    rng = set_seed(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_type[s["anchor_type"]].append(s)
    result: list[dict] = []
    for anchor_type in data_gen.ANCHOR_TYPES:
        pool = by_type[anchor_type]
        if len(pool) < per_type:
            raise ValueError(f"{anchor_type} 只有 {len(pool)} 条，不够抽 {per_type} 条")
        result.extend(rng.sample(pool, per_type))
    return result


def _write_csv(rows, fields, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _compute_retrieval_metrics(sample, retrieved):
    """计算一条样本的全部检索指标。"""
    answer = sample["answer"]
    hard_negs = sample.get("hard_negative_answers", [])
    target_hit = int(metrics.retrieval_hit(retrieved, answer))
    neg_hit = 0
    if hard_negs:
        neg_hit = int(any(metrics.retrieval_hit(retrieved, neg) for neg in hard_negs))
    n_target_hits = sum(1 for rc in retrieved if answer in rc.text)
    precision = round(n_target_hits / len(retrieved), 4) if retrieved else ""

    target_rank = -1
    num_hard_neg_retrieved = 0
    for rank_idx, rc in enumerate(retrieved):
        if answer in rc.text and target_rank == -1:
            target_rank = rank_idx + 1
        for neg in hard_negs:
            if neg in rc.text:
                num_hard_neg_retrieved += 1
                break
    target_retrieved = int(target_rank > 0)
    if target_rank == -1:
        target_rank = ""

    return {
        "retrieval_hit": target_hit,
        "retrieval_precision": precision,
        "wrong_retrieval_hit": neg_hit,
        "target_retrieved": target_retrieved,
        "target_rank": target_rank,
        "num_hard_negatives_retrieved": num_hard_neg_retrieved,
    }


def _make_pred_row(sample, method_name, prediction, retrieval_fields, wt, tk):
    """组装一行预测。"""
    answer = sample["answer"]
    anchor_type = sample["anchor_type"]
    hard_negs = sample.get("hard_negative_answers", [])
    pred_norm = metrics.normalize_answer(prediction)
    pred_contains_target = int(metrics.normalize_answer(answer) in pred_norm) if pred_norm else 0
    pred_contains_neg = 0
    if hard_negs:
        pred_contains_neg = int(any(metrics.normalize_answer(neg) in pred_norm for neg in hard_negs))
    confused = int(pred_contains_neg and not pred_contains_target and prediction.strip() != "UNKNOWN")

    row = {
        "sample_id": sample["sample_id"],
        "anchor_type": anchor_type,
        "method": method_name,
        "prediction": prediction,
        "answer": answer,
        "exact_match": int(metrics.exact_match(prediction, answer, anchor_type)),
        "prompt_tokens_approx": "",
        "extra_tokens": "",
        "window_tokens": wt,
        "top_k": tk,
    }
    # 填入检索字段（仅 rehydrate 有值）
    for k in ["retrieval_hit", "retrieval_precision", "wrong_retrieval_hit",
               "target_retrieved", "target_rank", "num_hard_negatives_retrieved"]:
        row[k] = retrieval_fields.get(k, "")
    row["prediction_contains_target"] = pred_contains_target
    row["prediction_contains_hard_negative"] = pred_contains_neg
    row["confused_by_hard_negative"] = confused
    return row


def _aggregate(rows):
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_key[(r["method"], r["window_tokens"], r["top_k"])].append(r)

    summary = []
    for (method, wt, tk), rs in sorted(by_key.items()):
        n = len(rs)
        em = sum(r["exact_match"] for r in rs) / n

        def avg_f(key):
            vals = [r[key] for r in rs if r[key] not in ("", None)]
            return round(sum(vals) / len(vals), 4) if vals else ""

        def rate_f(key):
            vals = [r[key] for r in rs if r[key] not in ("", None)]
            return round(sum(vals) / len(vals), 4) if vals else ""

        summary.append({
            "method": method, "n": n,
            "exact_match_rate": round(em, 4),
            "retrieval_hit_rate": rate_f("retrieval_hit"),
            "retrieval_precision": avg_f("retrieval_precision"),
            "wrong_retrieval_rate": rate_f("wrong_retrieval_hit"),
            "target_retrieved_rate": rate_f("target_retrieved"),
            "avg_target_rank": avg_f("target_rank"),
            "avg_hard_neg_retrieved": avg_f("num_hard_negatives_retrieved"),
            "prediction_contains_target_rate": rate_f("prediction_contains_target"),
            "prediction_contains_hard_negative_rate": rate_f("prediction_contains_hard_negative"),
            "confusion_rate": rate_f("confused_by_hard_negative"),
            "avg_prompt_tokens_approx": round(sum(r["prompt_tokens_approx"] for r in rs if isinstance(r["prompt_tokens_approx"], (int, float))) / n, 1),
            "avg_extra_tokens": round(sum(r["extra_tokens"] for r in rs if isinstance(r["extra_tokens"], (int, float))) / n, 1),
            "window_tokens": wt, "top_k": tk,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description="HF-v2-mini 实验")
    parser.add_argument("--data", default=str(ROOT / "data" / "processed" / "smoke_500_v2.jsonl"))
    parser.add_argument("--per-type", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--window-tokens", type=int, default=1024)
    parser.add_argument("--top-k-values", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--predictions", default=str(ROOT / "outputs" / "predictions" / "smoke_v2_mini_hf.csv"))
    parser.add_argument("--metrics", default=str(ROOT / "outputs" / "metrics" / "smoke_v2_mini_hf.csv"))
    parser.add_argument("--analysis", default=str(ROOT / "outputs" / "metrics" / "smoke_v2_mini_hf_analysis.csv"))
    args = parser.parse_args()

    set_seed(args.seed)
    all_samples = data_gen.read_jsonl(args.data)
    samples = _subsample_v2(all_samples, args.per_type, args.seed)
    print(f"[mini] subsampled {len(samples)} samples ({args.per_type}/type)")

    # 打印配置
    print(f"[mini] model={args.model_name} device={args.device} max_new_tokens={args.max_new_tokens} temperature={args.temperature}")
    print(f"[mini] window_tokens={args.window_tokens} top_k_values={args.top_k_values}")

    # 加载模型
    backend = get_backend("hf", model_name=args.model_name, device=args.device,
                          max_new_tokens=args.max_new_tokens, temperature=args.temperature)

    wt = args.window_tokens

    # === Phase 1: 缓存不依赖 top_k 的方法 ===
    print("[mini] Phase 1: generating full_context / sliding_window / phoenix_no_rehydrate (cached)")
    cached: dict[tuple[str, str], dict] = {}  # (sample_id, method) -> row
    for i, sample in enumerate(samples):
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(samples)}]")
        for method_name in ["full_context", "sliding_window", "phoenix_no_rehydrate"]:
            if method_name == "full_context":
                prompt = methods.full_context(sample)
            elif method_name == "sliding_window":
                prompt = methods.sliding_window(sample, window_tokens=wt)
            else:
                prompt = methods.phoenix_no_rehydrate(sample, window_tokens=wt)
            prediction = backend.generate(prompt)
            sliding_prompt = methods.sliding_window(sample, window_tokens=wt)
            row = _make_pred_row(sample, method_name, prediction, {}, wt, 0)
            row["prompt_tokens_approx"] = tokenization.count_tokens(prompt)
            row["extra_tokens"] = metrics.extra_tokens(prompt, sliding_prompt)
            # top_k=0 表示"不适用"，后面写 CSV 时保持原值
            cached[(sample["sample_id"], method_name)] = row

    # === Phase 2: phoenix_rehydrate_sim per top_k ===
    all_rows: list[dict] = []
    for top_k in args.top_k_values:
        print(f"[mini] Phase 2: generating phoenix_rehydrate_sim top_k={top_k}")
        for i, sample in enumerate(samples):
            if (i + 1) % 20 == 0:
                print(f"  [{i+1}/{len(samples)}]")
            prompt = methods.phoenix_rehydrate_sim(sample, window_tokens=wt, top_k=top_k)
            prediction = backend.generate(prompt)
            retrieved = methods.rehydrate_retrieved_chunks(sample, top_k=top_k)
            ret_fields = _compute_retrieval_metrics(sample, retrieved)
            sliding_prompt = methods.sliding_window(sample, window_tokens=wt)
            row = _make_pred_row(sample, "phoenix_rehydrate_sim", prediction, ret_fields, wt, top_k)
            row["prompt_tokens_approx"] = tokenization.count_tokens(prompt)
            row["extra_tokens"] = metrics.extra_tokens(prompt, sliding_prompt)
            all_rows.append(row)

    # === 合并：缓存方法对每个 top_k 复制一份 ===
    for top_k in args.top_k_values:
        for (sid, method_name), row in cached.items():
            merged = dict(row)
            merged["top_k"] = top_k
            all_rows.append(merged)

    # 排序：sample_id, method, top_k
    all_rows.sort(key=lambda r: (r["sample_id"], r["method"], r["top_k"]))

    # 写 CSV
    _write_csv(all_rows, PRED_FIELDS, args.predictions)
    summary = _aggregate(all_rows)
    _write_csv(summary, METRIC_FIELDS, args.metrics)

    # 打印总览
    print(f"\n[mini] wrote {len(all_rows)} predictions -> {args.predictions}")
    print(f"[mini] wrote {len(summary)} metric rows -> {args.metrics}")
    print(f"\n{'method':<24}{'wt':<6}{'tk':<4}{'n':<5}{'EM':<8}{'hit':<8}{'prec':<8}{'wrong':<8}{'confused':<10}")
    for r in summary:
        print(
            f"{r['method']:<24}{r['window_tokens']:<6}{r['top_k']:<4}{r['n']:<5}"
            f"{r['exact_match_rate']:<8}{str(r['retrieval_hit_rate']):<8}"
            f"{str(r['retrieval_precision']):<8}{str(r['wrong_retrieval_rate']):<8}"
            f"{str(r['confusion_rate']):<10}"
        )

    # 写详细分析
    _write_analysis(all_rows, args.analysis)
    print(f"[mini] wrote analysis -> {args.analysis}")


def _write_analysis(rows, out_path):
    """写多维分析 CSV。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _group(rows, keys):
        groups = defaultdict(list)
        for r in rows:
            groups[tuple(r[k] for k in keys)].append(r)
        return groups

    def _agg(rs):
        n = len(rs)
        em = sum(r["exact_match"] for r in rs) / n
        def avg(k):
            vals = [r[k] for r in rs if r[k] not in ("", None)]
            return round(sum(vals)/len(vals), 4) if vals else ""
        def rate(k):
            vals = [r[k] for r in rs if r[k] not in ("", None)]
            return round(sum(vals)/len(vals), 4) if vals else ""
        return {
            "n": n, "exact_match_rate": round(em, 4),
            "retrieval_hit_rate": rate("retrieval_hit"),
            "retrieval_precision": avg("retrieval_precision"),
            "wrong_retrieval_rate": rate("wrong_retrieval_hit"),
            "target_retrieved_rate": rate("target_retrieved"),
            "avg_target_rank": avg("target_rank"),
            "avg_hard_neg_retrieved": avg("num_hard_negatives_retrieved"),
            "prediction_contains_target_rate": rate("prediction_contains_target"),
            "prediction_contains_hard_negative_rate": rate("prediction_contains_hard_negative"),
            "confusion_rate": rate("confused_by_hard_negative"),
        }

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        # by method × top_k
        w.writerow(["=== by method × top_k ==="])
        keys = ["exact_match_rate", "retrieval_hit_rate", "retrieval_precision",
                "wrong_retrieval_rate", "target_retrieved_rate", "avg_target_rank",
                "avg_hard_neg_retrieved", "prediction_contains_target_rate",
                "prediction_contains_hard_negative_rate", "confusion_rate"]
        w.writerow(["method", "top_k", "n"] + keys)
        for (m, tk), rs in sorted(_group(rows, ["method", "top_k"]).items()):
            a = _agg(rs)
            w.writerow([m, tk, a["n"]] + [a[k] for k in keys])

        # by anchor_type (rehydrate only)
        w.writerow([])
        w.writerow(["=== rehydrate by anchor_type × top_k ==="])
        rehydrate = [r for r in rows if r["method"] == "phoenix_rehydrate_sim"]
        w.writerow(["anchor_type", "top_k", "n"] + keys)
        for (at, tk), rs in sorted(_group(rehydrate, ["anchor_type", "top_k"]).items()):
            a = _agg(rs)
            w.writerow([at, tk, a["n"]] + [a[k] for k in keys])

        # confusion examples
        w.writerow([])
        w.writerow(["=== confused samples (rehydrate, top_k=5) ==="])
        confused = [r for r in rows if r.get("confused_by_hard_negative") == 1 and r["method"] == "phoenix_rehydrate_sim" and r["top_k"] == 5]
        w.writerow(["sample_id", "anchor_type", "prediction", "answer", "hard_neg_in_pred"])
        for r in confused[:20]:
            w.writerow([r["sample_id"], r["anchor_type"], r["prediction"], r["answer"], r["prediction_contains_hard_negative"]])


if __name__ == "__main__":
    main()
