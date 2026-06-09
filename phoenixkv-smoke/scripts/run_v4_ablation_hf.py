#!/usr/bin/env python3
"""PhoenixKV-v4 ablation: no_candidate vs candidate_only。

只跑两个 ablation 方法，用已有 v2/v3/v4 结果做对照。

输出：
- outputs/predictions/smoke_v4_ablation_hf.csv
- outputs/metrics/smoke_v4_ablation_hf.csv
- outputs/metrics/smoke_v4_ablation_hf_analysis.csv
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import data_gen, methods, metrics, tokenization  # noqa: E402
from phoenixkv_smoke.config_io import set_seed  # noqa: E402
from phoenixkv_smoke.model_backend import get_backend  # noqa: E402
from phoenixkv_smoke.run_experiment import METRIC_FIELDS, PRED_FIELDS  # noqa: E402


def _write_csv(rows, fields, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _compute_retrieval_metrics(sample, retrieved):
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
        "retrieval_hit": target_hit, "retrieval_precision": precision,
        "wrong_retrieval_hit": neg_hit, "target_retrieved": target_retrieved,
        "target_rank": target_rank, "num_hard_negatives_retrieved": num_hard_neg_retrieved,
    }


def _make_pred_row(sample, method_name, prediction, retrieval_fields, wt, tk):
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
        "sample_id": sample["sample_id"], "anchor_type": anchor_type,
        "method": method_name, "prediction": prediction, "answer": answer,
        "exact_match": int(metrics.exact_match(prediction, answer, anchor_type)),
        "prompt_tokens_approx": "", "extra_tokens": "",
        "window_tokens": wt, "top_k": tk,
    }
    for k in ["retrieval_hit", "retrieval_precision", "wrong_retrieval_hit",
               "target_retrieved", "target_rank", "num_hard_negatives_retrieved"]:
        row[k] = retrieval_fields.get(k, "")
    row["prediction_contains_target"] = pred_contains_target
    row["prediction_contains_hard_negative"] = pred_contains_neg
    row["confused_by_hard_negative"] = confused
    return row


def _agg(rs):
    n = len(rs)
    em = sum(int(r["exact_match"]) for r in rs) / n
    def rate(k):
        vals = [int(r[k]) for r in rs if r.get(k) not in ("", None)]
        return round(sum(vals)/len(vals), 4) if vals else ""
    def avg(k):
        vals = [float(r[k]) for r in rs if r.get(k) not in ("", None)]
        return round(sum(vals)/len(vals), 4) if vals else ""
    extra_vals = [float(r["extra_tokens"]) for r in rs if r.get("extra_tokens") not in ("", None)]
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
        "avg_extra_tokens": round(sum(extra_vals)/len(extra_vals), 1) if extra_vals else "",
    }


def _classify_error(r):
    pred = r["prediction"]
    answer = r["answer"]
    tgt_retrieved = r.get("target_retrieved", "")
    confused = r.get("confused_by_hard_negative", "")
    anchor_type = r["anchor_type"]
    if tgt_retrieved == "0": return "target_not_retrieved"
    if confused == "1": return "hard_negative_confusion"
    if anchor_type == "number" and len(re.findall(r"\d+", pred)) > 1: return "multiple_answer_output"
    if anchor_type == "date" and len(re.findall(r"\d{4}-\d{2}-\d{2}", pred)) > 1: return "multiple_answer_output"
    if anchor_type == "code_symbol":
        syms = re.findall(r"[a-z_]+", pred.lower())
        if sum(1 for s in syms if "_" in s and len(s) > 5) > 1: return "multiple_answer_output"
    ans_clean = re.sub(r"[^a-z0-9]", "", answer.lower())
    pred_clean = re.sub(r"[^a-z0-9]", "", pred.lower())
    if ans_clean and ans_clean in pred_clean: return "format_mismatch"
    if anchor_type == "date" and answer[:7] in pred: return "format_mismatch"
    if anchor_type == "number" and answer[:3] in re.sub(r"[^0-9]", "", pred): return "format_mismatch"
    if anchor_type == "code_symbol" and answer.replace("()", "").strip() in pred: return "format_mismatch"
    if anchor_type == "date":
        months = {"01":"january","02":"february","03":"march","04":"april","05":"may","06":"june",
                  "07":"july","08":"august","09":"september","10":"october","11":"november","12":"december"}
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", answer)
        if m:
            mn = months.get(m.group(2), "")
            if mn in pred.lower() and (str(int(m.group(3))) in pred or m.group(1) in pred):
                return "format_mismatch"
    refusal_kw = ["cannot", "can't", "don't have", "not sure", "unclear",
                  "unable", "no specific", "no mention", "seems like",
                  "it appears", "provided a series", "could you please",
                  "it sounds like", "based on the context", "collection of words",
                  "rather than", "fragments of text", "no clear"]
    if any(kw in pred.lower() for kw in refusal_kw): return "model_refusal_or_uncertain"
    return "other"


def main():
    import argparse
    parser = argparse.ArgumentParser(description="PhoenixKV-v4 ablation")
    parser.add_argument("--data", default=str(ROOT / "data" / "processed" / "smoke_500_v2.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--window-tokens", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--v2-predictions", default=str(ROOT / "outputs" / "predictions" / "smoke_v2_full_hf.csv"))
    parser.add_argument("--v3-predictions", default=str(ROOT / "outputs" / "predictions" / "smoke_v3_structured_hf.csv"))
    parser.add_argument("--v4-predictions", default=str(ROOT / "outputs" / "predictions" / "smoke_v4_type_adaptive_hf.csv"))
    parser.add_argument("--predictions", default=str(ROOT / "outputs" / "predictions" / "smoke_v4_ablation_hf.csv"))
    parser.add_argument("--metrics-out", default=str(ROOT / "outputs" / "metrics" / "smoke_v4_ablation_hf.csv"))
    parser.add_argument("--analysis", default=str(ROOT / "outputs" / "metrics" / "smoke_v4_ablation_hf_analysis.csv"))
    args = parser.parse_args()

    set_seed(args.seed)
    samples = data_gen.read_jsonl(args.data)
    print(f"[ablation] loaded {len(samples)} samples")

    backend = get_backend("hf", model_name=args.model_name, device=args.device,
                          max_new_tokens=args.max_new_tokens, temperature=args.temperature)

    wt, tk = args.window_tokens, args.top_k

    # === Generate two ablation methods ===
    ablation_methods = [
        "phoenix_rehydrate_type_adaptive_no_candidate",
        "phoenix_rehydrate_type_adaptive_candidate_only",
    ]
    ablation_rows = []
    for method_name in ablation_methods:
        print(f"[ablation] generating {method_name} (window={wt}, top_k={tk})")
        fn = methods.METHODS[method_name]
        for i, sample in enumerate(samples):
            if (i + 1) % 100 == 0:
                print(f"  [{i+1}/{len(samples)}]")
            prompt = fn(sample, window_tokens=wt, top_k=tk)
            prediction = backend.generate(prompt)
            retrieved = methods.rehydrate_structured_chunks(sample, top_k=tk)
            ret_fields = _compute_retrieval_metrics(sample, retrieved)
            sliding_prompt = methods.sliding_window(sample, window_tokens=wt)
            row = _make_pred_row(sample, method_name, prediction, ret_fields, wt, tk)
            row["prompt_tokens_approx"] = tokenization.count_tokens(prompt)
            row["extra_tokens"] = metrics.extra_tokens(prompt, sliding_prompt)
            ablation_rows.append(row)

    # === Load comparison data ===
    comparison_methods = {
        "full_context", "sliding_window", "phoenix_no_rehydrate",
        "phoenix_rehydrate_sim", "phoenix_rehydrate_structured",
        "phoenix_rehydrate_type_adaptive",
    }
    comparison_rows = []
    seen_methods = set()
    for path in [args.v2_predictions, args.v3_predictions, args.v4_predictions]:
        with open(path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["top_k"] == str(tk) and r["method"] in comparison_methods and r["method"] not in seen_methods:
                    comparison_rows.append(dict(r))
        # 标记该文件中已出现的方法，避免从后续文件重复加载
        seen_methods.update(r["method"] for r in comparison_rows)

    all_rows = comparison_rows + ablation_rows
    all_rows.sort(key=lambda r: (r["sample_id"], r["method"]))
    _write_csv(all_rows, PRED_FIELDS, args.predictions)

    # === Aggregate ===
    by_method = defaultdict(list)
    for r in all_rows:
        by_method[r["method"]].append(r)

    # 保持方法顺序
    method_order = [
        "full_context", "sliding_window", "phoenix_no_rehydrate",
        "phoenix_rehydrate_sim", "phoenix_rehydrate_structured",
        "phoenix_rehydrate_type_adaptive",
        "phoenix_rehydrate_type_adaptive_no_candidate",
        "phoenix_rehydrate_type_adaptive_candidate_only",
    ]
    summary = []
    for m in method_order:
        if m in by_method:
            summary.append({"method": m, **_agg(by_method[m])})
    _write_csv(summary, METRIC_FIELDS, args.metrics_out)

    # === Print overall ===
    print(f"\n{'method':<52}{'n':<5}{'EM':<8}{'conf':<8}{'extra_tok':<10}")
    for s in summary:
        print(f"{s['method']:<52}{s['n']:<5}{s['exact_match_rate']:<8}"
              f"{str(s['confusion_rate']):<8}{str(s['avg_extra_tokens']):<10}")

    # === By anchor_type ===
    rehydrate_all = [m for m in method_order if "rehydrate" in m]
    by_mt = defaultdict(list)
    for r in all_rows:
        if r["method"] in rehydrate_all:
            by_mt[(r["method"], r["anchor_type"])].append(r)

    print(f"\n--- by anchor_type EM (all rehydrate variants, top_k={tk}) ---")
    header = f"{'method':<52}" + "".join(f"{at:<14}" for at in ["code_symbol","date","entity","number","preference"])
    print(header)
    for m in method_order:
        if "rehydrate" not in m:
            continue
        ems = []
        for at in ["code_symbol", "date", "entity", "number", "preference"]:
            rs = by_mt.get((m, at), [])
            em = sum(int(r["exact_match"]) for r in rs) / len(rs) if rs else 0
            ems.append(f"{em:.3f}")
        print(f"{m:<52}" + "".join(f"{e:<14}" for e in ems))

    # === Confusion by anchor_type ===
    print(f"\n--- confusion by anchor_type ---")
    print(header)
    for m in method_order:
        if "rehydrate" not in m:
            continue
        confs = []
        for at in ["code_symbol", "date", "entity", "number", "preference"]:
            rs = by_mt.get((m, at), [])
            vals = [int(r["confused_by_hard_negative"]) for r in rs if r.get("confused_by_hard_negative") not in ("", None)]
            conf = f"{sum(vals)/len(vals):.3f}" if vals else "-"
            confs.append(conf)
        print(f"{m:<52}" + "".join(f"{c:<14}" for c in confs))

    # === Error distribution ===
    print(f"\n--- error_type distribution ---")
    for m in method_order:
        if "rehydrate" not in m:
            continue
        errs = [r for r in all_rows if r["method"] == m and int(r["exact_match"]) == 0]
        for r in errs:
            r["error_type"] = _classify_error(r)
        dist = Counter(r["error_type"] for r in errs)
        if errs:
            print(f"  {m} ({len(errs)} errors):")
            for et, cnt in sorted(dist.items(), key=lambda x: ["target_not_retrieved","hard_negative_confusion","multiple_answer_output","format_mismatch","model_refusal_or_uncertain","other"].index(x[0]) if x[0] in ["target_not_retrieved","hard_negative_confusion","multiple_answer_output","format_mismatch","model_refusal_or_uncertain","other"] else 9):
                print(f"    {et:<35} {cnt}")

    # === Write analysis CSV ===
    with open(args.analysis, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["=== overall ==="])
        w.writerow(["method", "n", "exact_match_rate", "confusion_rate", "avg_extra_tokens"])
        for s in summary:
            w.writerow([s["method"], s["n"], s["exact_match_rate"], s["confusion_rate"], s["avg_extra_tokens"]])
        w.writerow([])
        w.writerow(["=== by anchor_type EM ==="])
        w.writerow(["method"] + ["code_symbol","date","entity","number","preference"])
        for m in method_order:
            if "rehydrate" not in m: continue
            ems = []
            for at in ["code_symbol","date","entity","number","preference"]:
                rs = by_mt.get((m, at), [])
                em = round(sum(int(r["exact_match"]) for r in rs) / len(rs), 4) if rs else ""
                ems.append(em)
            w.writerow([m] + ems)
        w.writerow([])
        w.writerow(["=== error_type distribution ==="])
        w.writerow(["method", "error_type", "count"])
        for m in method_order:
            if "rehydrate" not in m: continue
            errs = [r for r in all_rows if r["method"] == m and int(r["exact_match"]) == 0]
            for r in errs:
                r["error_type"] = _classify_error(r)
            dist = Counter(r["error_type"] for r in errs)
            for et, cnt in dist.items():
                w.writerow([m, et, cnt])

    print(f"\n[ablation] wrote {len(ablation_rows)} ablation predictions -> {args.predictions}")
    print(f"[ablation] wrote metrics -> {args.metrics_out}")
    print(f"[ablation] wrote analysis -> {args.analysis}")


if __name__ == "__main__":
    main()
