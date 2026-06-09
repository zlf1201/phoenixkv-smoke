"""实验主流程：构造四个方法的 prompt -> 调用 backend 生成 -> 评测 -> 写两份 CSV。

1. 读取数据集 jsonl
2. 对每个 sample 构造 full_context / sliding_window / phoenix_no_rehydrate /
   phoenix_rehydrate_sim 四个 prompt
3. backend.generate 得到预测
4. 逐样本预测 -> outputs/predictions/smoke_predictions.csv
5. 聚合指标       -> outputs/metrics/smoke_metrics.csv

默认 backend 为 EchoOracleBackend（仅用于打通 pipeline，不是正式模型结果）；可传入
HuggingFaceBackend 等其它实现。

retrieval_hit 只对 phoenix_rehydrate_sim 有意义（只有它做检索），其余方法该列留空。
extra_tokens 定义为「该方法 prompt 相比同一样本 sliding_window prompt 多出的近似 token」。
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from . import data_gen, methods, metrics, tokenization
from .config_io import Config, set_seed
from .model_backend import BaseModelBackend, EchoOracleBackend

PRED_FIELDS = [
    "sample_id",
    "anchor_type",
    "method",
    "prediction",
    "answer",
    "exact_match",
    "retrieval_hit",
    "retrieval_precision",
    "wrong_retrieval_hit",
    "target_retrieved",
    "target_rank",
    "num_hard_negatives_retrieved",
    "prediction_contains_target",
    "prediction_contains_hard_negative",
    "confused_by_hard_negative",
    "prompt_tokens_approx",
    "extra_tokens",
    "window_tokens",
    "top_k",
]
METRIC_FIELDS = [
    "method",
    "n",
    "exact_match_rate",
    "retrieval_hit_rate",
    "retrieval_precision",
    "wrong_retrieval_rate",
    "target_retrieved_rate",
    "avg_target_rank",
    "avg_hard_neg_retrieved",
    "prediction_contains_target_rate",
    "prediction_contains_hard_negative_rate",
    "confusion_rate",
    "avg_prompt_tokens_approx",
    "avg_extra_tokens",
    "window_tokens",
    "top_k",
]


def _default_backend(samples: list[dict]) -> EchoOracleBackend:
    """用数据集里全部 answer 构造 EchoOracle（pipeline 冒烟用，非正式结果）。

    注意：v2 数据集里 hard_negative_answers 是其他样本的 target answer，
    所以 oracle 必须用所有 target answer 作为候选。但它无法区分同一 prompt 里的
    多个候选——此时用 per-sample 模式：每条样本单独构造 oracle。
    """
    answers = sorted({s["answer"] for s in samples}, key=len, reverse=True)
    return EchoOracleBackend(gold_answers=answers)


def _build_prompts(sample: dict, cfg: Config) -> dict[str, str]:
    return {
        "full_context": methods.full_context(sample),
        "sliding_window": methods.sliding_window(sample, window_tokens=cfg.window_tokens),
        "phoenix_no_rehydrate": methods.phoenix_no_rehydrate(
            sample, window_tokens=cfg.window_tokens
        ),
        "phoenix_rehydrate_sim": methods.phoenix_rehydrate_sim(
            sample, window_tokens=cfg.window_tokens, top_k=cfg.top_k
        ),
        "phoenix_rehydrate_structured": methods.phoenix_rehydrate_structured(
            sample, window_tokens=cfg.window_tokens, top_k=cfg.top_k
        ),
        "phoenix_rehydrate_type_adaptive": methods.phoenix_rehydrate_type_adaptive(
            sample, window_tokens=cfg.window_tokens, top_k=cfg.top_k
        ),
        "phoenix_rehydrate_type_adaptive_no_candidate": methods.phoenix_rehydrate_type_adaptive_no_candidate(
            sample, window_tokens=cfg.window_tokens, top_k=cfg.top_k
        ),
        "phoenix_rehydrate_type_adaptive_candidate_only": methods.phoenix_rehydrate_type_adaptive_candidate_only(
            sample, window_tokens=cfg.window_tokens, top_k=cfg.top_k
        ),
    }


def _aggregate(rows: list[dict]) -> list[dict]:
    by_method: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)

    summary: list[dict] = []
    for method, rs in by_method.items():
        n = len(rs)
        em_rate = sum(r["exact_match"] for r in rs) / n if n else 0.0

        def _avg_filtered(key, rs=rs):
            vals = [r[key] for r in rs if r[key] not in ("", None)]
            return round(sum(vals) / len(vals), 4) if vals else ""

        def _rate_filtered(key, rs=rs):
            vals = [r[key] for r in rs if r[key] not in ("", None)]
            return round(sum(vals) / len(vals), 4) if vals else ""

        hit_rate = _rate_filtered("retrieval_hit")
        avg_prec = _avg_filtered("retrieval_precision")
        wrong_rate = _rate_filtered("wrong_retrieval_hit")
        tgt_retrieved_rate = _rate_filtered("target_retrieved")
        avg_tgt_rank = _avg_filtered("target_rank")
        avg_neg_ret = _avg_filtered("num_hard_negatives_retrieved")
        pred_tgt_rate = _rate_filtered("prediction_contains_target")
        pred_neg_rate = _rate_filtered("prediction_contains_hard_negative")
        confusion_rate = _rate_filtered("confused_by_hard_negative")

        avg_tok = sum(r["prompt_tokens_approx"] for r in rs) / n if n else 0.0
        avg_extra = sum(r["extra_tokens"] for r in rs) / n if n else 0.0
        summary.append(
            {
                "method": method,
                "n": n,
                "exact_match_rate": round(em_rate, 4),
                "retrieval_hit_rate": hit_rate,
                "retrieval_precision": avg_prec,
                "wrong_retrieval_rate": wrong_rate,
                "target_retrieved_rate": tgt_retrieved_rate,
                "avg_target_rank": avg_tgt_rank,
                "avg_hard_neg_retrieved": avg_neg_ret,
                "prediction_contains_target_rate": pred_tgt_rate,
                "prediction_contains_hard_negative_rate": pred_neg_rate,
                "confusion_rate": confusion_rate,
                "avg_prompt_tokens_approx": round(avg_tok, 1),
                "avg_extra_tokens": round(avg_extra, 1),
                "window_tokens": rs[0]["window_tokens"],
                "top_k": rs[0]["top_k"],
            }
        )
    return summary


def _write_csv(rows: list[dict], fields: list[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(
    cfg: Config,
    data_path: str | Path,
    predictions_path: str | Path,
    metrics_path: str | Path,
    backend: BaseModelBackend | None = None,
    method_names: list[str] | None = None,
    limit: int | None = None,
    window_tokens_override: int | None = None,
    top_k_override: int | None = None,
) -> tuple[list[dict], list[dict]]:
    set_seed(cfg.seed)
    samples = data_gen.read_jsonl(data_path)
    if limit is not None:
        samples = samples[:limit]
    if backend is None:
        backend = _default_backend(samples)

    # 允许外部覆盖 window_tokens / top_k（sweep 用）
    effective_cfg = Config(
        seed=cfg.seed,
        per_type=cfg.per_type,
        num_distractor_turns=cfg.num_distractor_turns,
        window_tokens=window_tokens_override if window_tokens_override is not None else cfg.window_tokens,
        top_k=top_k_override if top_k_override is not None else cfg.top_k,
        dataset_path=cfg.dataset_path,
        methods=cfg.methods,
        backend=cfg.backend,
        paths=cfg.paths,
        raw=cfg.raw,
    )

    # 选择要跑的方法（保持 METHODS 的规范顺序）
    selected = method_names or cfg.methods or list(methods.METHODS)
    unknown = [m for m in selected if m not in methods.METHODS]
    if unknown:
        raise ValueError(f"未知方法: {unknown}（可选：{list(methods.METHODS)}）")
    selected = [m for m in methods.METHODS if m in selected]

    rows: list[dict] = []
    wt = effective_cfg.window_tokens
    tk = effective_cfg.top_k
    # 判断是否 v2 数据（含 hard negatives）——若是，用 per-sample oracle 避免误匹配
    is_v2 = any("hard_negative_answers" in s for s in samples)
    for sample in samples:
        prompts = _build_prompts(sample, effective_cfg)
        sliding_prompt = prompts["sliding_window"]
        # 两种 retrieval：TF-IDF（v2 sim）和 typed（v3/v4 + ablations）
        retrieved_tfidf = methods.rehydrate_retrieved_chunks(sample, top_k=tk)
        retrieved_typed = methods.rehydrate_structured_chunks(sample, top_k=tk)
        retrieved_map = {
            "phoenix_rehydrate_sim": retrieved_tfidf,
            "phoenix_rehydrate_structured": retrieved_typed,
            "phoenix_rehydrate_type_adaptive": retrieved_typed,
            "phoenix_rehydrate_type_adaptive_no_candidate": retrieved_typed,
            "phoenix_rehydrate_type_adaptive_candidate_only": retrieved_typed,
        }

        # v2: 用 per-sample oracle（只含当前样本的 target answer）
        if is_v2 and isinstance(backend, EchoOracleBackend):
            sample_backend = EchoOracleBackend(gold_answers=[sample["answer"]])
        else:
            sample_backend = backend

        # 检索指标（仅 rehydrate 方法有意义）——按方法分别计算
        hard_negs = sample.get("hard_negative_answers", [])
        rehydrate_metrics = {}
        for rmethod, retrieved in retrieved_map.items():
            target_hit = int(metrics.retrieval_hit(retrieved, sample["answer"]))
            neg_hit = ""
            if hard_negs:
                neg_hit = int(any(
                    metrics.retrieval_hit(retrieved, neg) for neg in hard_negs
                ))
            n_target_hits = sum(1 for rc in retrieved if sample["answer"] in rc.text)
            precision = round(n_target_hits / len(retrieved), 4) if retrieved else ""
            target_rank = -1
            num_hard_neg_retrieved = 0
            for rank_idx, rc in enumerate(retrieved):
                if sample["answer"] in rc.text and target_rank == -1:
                    target_rank = rank_idx + 1
                for neg in hard_negs:
                    if neg in rc.text:
                        num_hard_neg_retrieved += 1
                        break
            target_retrieved = int(target_rank > 0)
            if target_rank == -1:
                target_rank = ""
            rehydrate_metrics[rmethod] = {
                "retrieval_hit": target_hit,
                "retrieval_precision": precision,
                "wrong_retrieval_hit": neg_hit,
                "target_retrieved": target_retrieved,
                "target_rank": target_rank,
                "num_hard_negatives_retrieved": num_hard_neg_retrieved,
            }

        for method_name in selected:
            prompt = prompts[method_name]
            prediction = sample_backend.generate(prompt)
            em = metrics.exact_match(prediction, sample["answer"], sample["anchor_type"])
            if method_name in rehydrate_metrics:
                rm = rehydrate_metrics[method_name]
                hit, prec, wrong = rm["retrieval_hit"], rm["retrieval_precision"], rm["wrong_retrieval_hit"]
                t_retrieved, t_rank, n_neg_ret = rm["target_retrieved"], rm["target_rank"], rm["num_hard_negatives_retrieved"]
            else:
                hit, prec, wrong = "", "", ""
                t_retrieved, t_rank, n_neg_ret = "", "", ""

            # 预测是否包含 target / hard negative
            pred_norm = metrics.normalize_answer(prediction)
            pred_contains_target = int(metrics.normalize_answer(sample["answer"]) in pred_norm) if pred_norm else 0
            pred_contains_neg = 0
            if hard_negs:
                pred_contains_neg = int(any(
                    metrics.normalize_answer(neg) in pred_norm for neg in hard_negs
                ))
            # confused: 预测包含 hard negative 但不包含 target（且不是 UNKNOWN）
            confused = 0
            if pred_contains_neg and not pred_contains_target and prediction.strip() != "UNKNOWN":
                confused = 1

            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "anchor_type": sample["anchor_type"],
                    "method": method_name,
                    "prediction": prediction,
                    "answer": sample["answer"],
                    "exact_match": int(em),
                    "retrieval_hit": hit,
                    "retrieval_precision": prec,
                    "wrong_retrieval_hit": wrong,
                    "target_retrieved": t_retrieved,
                    "target_rank": t_rank,
                    "num_hard_negatives_retrieved": n_neg_ret,
                    "prediction_contains_target": pred_contains_target,
                    "prediction_contains_hard_negative": pred_contains_neg,
                    "confused_by_hard_negative": confused,
                    "prompt_tokens_approx": tokenization.count_tokens(prompt),
                    "extra_tokens": metrics.extra_tokens(prompt, sliding_prompt),
                    "window_tokens": wt,
                    "top_k": tk,
                }
            )

    _write_csv(rows, PRED_FIELDS, predictions_path)
    summary = _aggregate(rows)
    _write_csv(summary, METRIC_FIELDS, metrics_path)
    return rows, summary
