#!/usr/bin/env python3
"""PhoenixKV-v3 structured experiment：只跑 phoenix_rehydrate_structured，用已有 v2 结果做对照。

实验设置：
- data: smoke_500_v2.jsonl（全部 500 条）
- window_tokens=1024, top_k=5
- model: Qwen/Qwen2.5-7B-Instruct, bf16, temperature=0, max_new_tokens=32

对照：从 smoke_v2_full_hf.csv 中取 full_context / sliding_window / phoenix_no_rehydrate
      的 top_k=5 行，以及 phoenix_rehydrate_sim 的 top_k=5 行。

输出：
- outputs/predictions/smoke_v3_structured_hf.csv
- outputs/metrics/smoke_v3_structured_hf.csv
- outputs/metrics/smoke_v3_structured_hf_analysis.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke import data_gen, methods, metrics, tokenization  # noqa: E402
from phoenixkv_smoke.config_io import Config, set_seed  # noqa: E402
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
        "retrieval_hit": target_hit,
        "retrieval_precision": precision,
        "wrong_retrieval_hit": neg_hit,
        "target_retrieved": target_retrieved,
        "target_rank": target_rank,
        "num_hard_negatives_retrieved": num_hard_neg_retrieved,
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
    for k in ["retrieval_hit", "retrieval_precision", "wrong_retrieval_hit",
               "target_retrieved", "target_rank", "num_hard_negatives_retrieved"]:
        row[k] = retrieval_fields.get(k, "")
    row["prediction_contains_target"] = pred_contains_target
    row["prediction_contains_hard_negative"] = pred_contains_neg
    row["confused_by_hard_negative"] = confused
    return row


def _classify_error(r, sample):
    """Classify a single error row."""
    pred = r["prediction"]
    answer = r["answer"]
    tgt_retrieved = r.get("target_retrieved", "")
    confused = r.get("confused_by_hard_negative", "")
    anchor_type = r["anchor_type"]

    if tgt_retrieved == "0":
        return "target_not_retrieved"
    if confused == "1":
        return "hard_negative_confusion"

    if anchor_type == "number":
        if len(re.findall(r"\d+", pred)) > 1:
            return "multiple_answer_output"
    elif anchor_type == "date":
        if len(re.findall(r"\d{4}-\d{2}-\d{2}", pred)) > 1:
            return "multiple_answer_output"
    elif anchor_type == "code_symbol":
        syms = re.findall(r"[a-z_]+", pred.lower())
        if sum(1 for s in syms if "_" in s and len(s) > 5) > 1:
            return "multiple_answer_output"

    ans_clean = re.sub(r"[^a-z0-9]", "", answer.lower())
    pred_clean = re.sub(r"[^a-z0-9]", "", pred.lower())
    if ans_clean and ans_clean in pred_clean:
        return "format_mismatch"
    if anchor_type == "date" and answer[:7] in pred:
        return "format_mismatch"
    if anchor_type == "number" and answer[:3] in re.sub(r"[^0-9]", "", pred):
        return "format_mismatch"
    if anchor_type == "code_symbol":
        if answer.replace("()", "").strip() in pred:
            return "format_mismatch"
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
    if any(kw in pred.lower() for kw in refusal_kw):
        return "model_refusal_or_uncertain"

    return "other"


def main():
    parser = argparse.ArgumentParser(description="PhoenixKV-v3 structured experiment")
    parser.add_argument("--data", default=str(ROOT / "data" / "processed" / "smoke_500_v2.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--window-tokens", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--v2-predictions", default=str(ROOT / "outputs" / "predictions" / "smoke_v2_full_hf.csv"))
    parser.add_argument("--predictions", default=str(ROOT / "outputs" / "predictions" / "smoke_v3_structured_hf.csv"))
    parser.add_argument("--metrics", default=str(ROOT / "outputs" / "metrics" / "smoke_v3_structured_hf.csv"))
    parser.add_argument("--analysis", default=str(ROOT / "outputs" / "metrics" / "smoke_v3_structured_hf_analysis.csv"))
    args = parser.parse_args()

    set_seed(args.seed)
    samples = data_gen.read_jsonl(args.data)
    print(f"[v3] loaded {len(samples)} samples")

    # Load HF model
    backend = get_backend("hf", model_name=args.model_name, device=args.device,
                          max_new_tokens=args.max_new_tokens, temperature=args.temperature)

    wt = args.window_tokens
    tk = args.top_k

    # === Generate phoenix_rehydrate_structured ===
    print(f"[v3] generating phoenix_rehydrate_structured (window={wt}, top_k={tk})")
    v3_rows = []
    for i, sample in enumerate(samples):
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(samples)}]")
        prompt = methods.phoenix_rehydrate_structured(sample, window_tokens=wt, top_k=tk)
        prediction = backend.generate(prompt)
        retrieved = methods.rehydrate_structured_chunks(sample, top_k=tk)
        ret_fields = _compute_retrieval_metrics(sample, retrieved)
        sliding_prompt = methods.sliding_window(sample, window_tokens=wt)
        row = _make_pred_row(sample, "phoenix_rehydrate_structured", prediction, ret_fields, wt, tk)
        row["prompt_tokens_approx"] = tokenization.count_tokens(prompt)
        row["extra_tokens"] = metrics.extra_tokens(prompt, sliding_prompt)
        v3_rows.append(row)

    # === Load v2 results for comparison (top_k=5 only) ===
    print("[v3] loading v2 results for comparison...")
    v2_rows = []
    with open(args.v2_predictions, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["top_k"] == str(tk):
                v2_rows.append(r)

    # Combine: v2 control methods + v2 rehydrate + v3 structured
    all_rows = []
    # v2 control methods (top_k=5)
    for r in v2_rows:
        if r["method"] in ("full_context", "sliding_window", "phoenix_no_rehydrate", "phoenix_rehydrate_sim"):
            all_rows.append(dict(r))
    # v3 structured
    all_rows.extend(v3_rows)
    all_rows.sort(key=lambda r: (r["sample_id"], r["method"]))

    # Write predictions
    _write_csv(all_rows, PRED_FIELDS, args.predictions)

    # === Aggregate ===
    def _agg(rs):
        n = len(rs)
        em = sum(int(r["exact_match"]) for r in rs) / n
        def avg(k):
            vals = [float(r[k]) for r in rs if r.get(k) not in ("", None)]
            return round(sum(vals)/len(vals), 4) if vals else ""
        def rate(k):
            vals = [int(r[k]) for r in rs if r.get(k) not in ("", None)]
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
            "avg_prompt_tokens_approx": round(sum(
                float(r["prompt_tokens_approx"]) for r in rs
                if r.get("prompt_tokens_approx") not in ("", None)
            ) / n, 1),
            "avg_extra_tokens": round(sum(
                float(r["extra_tokens"]) for r in rs
                if r.get("extra_tokens") not in ("", None)
            ) / n, 1),
            "window_tokens": wt, "top_k": tk,
        }

    # by method
    by_method = {}
    for r in all_rows:
        by_method.setdefault(r["method"], []).append(r)
    summary = [{"method": m, **_agg(rs)} for m, rs in sorted(by_method.items())]
    _write_csv(summary, METRIC_FIELDS, args.metrics)

    # === Print comparison ===
    print(f"\n{'method':<32}{'n':<5}{'EM':<8}{'hit':<8}{'prec':<8}{'wrong':<8}{'conf':<8}")
    for s in summary:
        print(
            f"{s['method']:<32}{s['n']:<5}{s['exact_match_rate']:<8}"
            f"{str(s['retrieval_hit_rate']):<8}{str(s['retrieval_precision']):<8}"
            f"{str(s['wrong_retrieval_rate']):<8}{str(s['confusion_rate']):<8}"
        )

    # === Detailed analysis ===
    # by anchor_type (rehydrate_sim vs rehydrate_structured)
    rehydrate_methods = {"phoenix_rehydrate_sim", "phoenix_rehydrate_structured"}
    rehydrate_rows = [r for r in all_rows if r["method"] in rehydrate_methods]

    by_mt = defaultdict(list)
    for r in rehydrate_rows:
        by_mt[(r["method"], r["anchor_type"])].append(r)

    print(f"\n--- rehydrate by anchor_type (v2 sim vs v3 structured, top_k={tk}) ---")
    print(f"{'method':<32}{'anchor_type':<14}{'n':<5}{'EM':<8}{'hit':<8}{'conf':<8}")
    for (m, at), rs in sorted(by_mt.items()):
        n = len(rs)
        em = sum(int(r["exact_match"]) for r in rs) / n
        def rate(k, rs=rs):
            vals = [int(r[k]) for r in rs if r.get(k) not in ("", None)]
            return round(sum(vals)/len(vals), 4) if vals else ""
        print(f"{m:<32}{at:<14}{n:<5}{em:<8}{str(rate('retrieval_hit')):<8}{str(rate('confused_by_hard_negative')):<8}")

    # Error type distribution
    samples_dict = {s["sample_id"]: s for s in samples}
    v3_errors = [r for r in v3_rows if int(r["exact_match"]) == 0]
    for r in v3_errors:
        r["error_type"] = _classify_error(r, samples_dict[r["sample_id"]])

    v2_sim_errors = [r for r in v2_rows if r["method"] == "phoenix_rehydrate_sim" and int(r["exact_match"]) == 0]
    for r in v2_sim_errors:
        r["error_type"] = _classify_error(r, samples_dict[r["sample_id"]])

    error_priority = {"target_not_retrieved": 0, "hard_negative_confusion": 1,
                      "multiple_answer_output": 2, "format_mismatch": 3,
                      "model_refusal_or_uncertain": 4, "other": 5}

    print(f"\n--- error_type distribution (v2 sim vs v3 structured, top_k={tk}) ---")
    for label, errs in [("v2 rehydrate_sim", v2_sim_errors), ("v3 rehydrate_structured", v3_errors)]:
        dist = Counter(e.get("error_type", "unknown") for e in errs)
        print(f"  {label} ({len(errs)} errors):")
        for et, cnt in sorted(dist.items(), key=lambda x: error_priority.get(x[0], 9)):
            print(f"    {et:<35} {cnt} ({cnt/len(errs)*100:.1f}%)")

    # Write analysis CSV
    with open(args.analysis, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["=== v2 sim vs v3 structured by anchor_type ==="])
        w.writerow(["method", "anchor_type", "n", "exact_match_rate", "retrieval_hit_rate", "confusion_rate"])
        for (m, at), rs in sorted(by_mt.items()):
            n = len(rs)
            em = sum(int(r["exact_match"]) for r in rs) / n
            def rate(k, rs=rs):
                vals = [int(r[k]) for r in rs if r.get(k) not in ("", None)]
                return round(sum(vals)/len(vals), 4) if vals else ""
            w.writerow([m, at, n, round(em, 4), rate("retrieval_hit"), rate("confused_by_hard_negative")])

        w.writerow([])
        w.writerow(["=== error_type distribution ==="])
        w.writerow(["version", "error_type", "count", "pct"])
        for label, errs in [("v2_sim", v2_sim_errors), ("v3_structured", v3_errors)]:
            dist = Counter(e.get("error_type", "unknown") for e in errs)
            for et, cnt in sorted(dist.items(), key=lambda x: error_priority.get(x[0], 9)):
                w.writerow([label, et, cnt, round(cnt/len(errs), 4) if errs else 0])

        w.writerow([])
        w.writerow(["=== v3 confusion examples (max 5) ==="])
        w.writerow(["sample_id", "anchor_type", "answer", "prediction"])
        confused_v3 = [r for r in v3_errors if r.get("error_type") == "hard_negative_confusion"]
        for r in confused_v3[:5]:
            w.writerow([r["sample_id"], r["anchor_type"], r["answer"], r["prediction"][:150]])

    print(f"\n[v3] wrote {len(v3_rows)} structured predictions -> {args.predictions}")
    print(f"[v3] wrote metrics -> {args.metrics}")
    print(f"[v3] wrote analysis -> {args.analysis}")


if __name__ == "__main__":
    main()
