"""评测指标。

核心：
- normalize_answer : 通用答案归一化
- exact_match      : 按 anchor_type 应用不同的匹配规则

额外指标：
- retrieval_hit    : retrieved chunks 中是否包含 gold answer
- extra_tokens     : phoenix prompt 相比 sliding prompt 多出的近似 token 数
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from . import tokenization


def normalize_answer(text: str) -> str:
    """通用归一化：小写、去首尾空白、折叠内部空白、去掉美元符号与逗号。"""
    text = str(text).lower().strip()
    text = text.replace("$", "").replace(",", "")
    text = re.sub(r"\s+", " ", text)
    return text


def _strip_call(text: str) -> str:
    """去掉空调用括号：compute_delta_cache() -> compute_delta_cache。"""
    return re.sub(r"\(\s*\)", "", text)


def exact_match(prediction: str, answer: str, anchor_type: str) -> bool:
    """按 anchor_type 判断 prediction 是否答对 answer。

    规则：
    - number      : 去掉逗号、美元符号、空格后做包含匹配
    - date        : 简单字符串包含匹配（如 2027-04-18）
    - code_symbol : compute_delta_cache 与 compute_delta_cache() 都算对
    - entity/preference : lowercase 后包含匹配
    """
    pred = normalize_answer(prediction)
    ans = normalize_answer(answer)
    if not ans:
        return False

    if anchor_type == "number":
        pred_n = pred.replace(" ", "")
        ans_n = ans.replace(" ", "")
        return ans_n in pred_n

    if anchor_type == "date":
        return ans in pred

    if anchor_type == "code_symbol":
        return _strip_call(ans) in _strip_call(pred)

    if anchor_type in ("entity", "preference"):
        return ans in pred

    # 未知类型：退化为包含匹配
    return ans in pred


def _chunk_text(chunk) -> str:
    """兼容 retrieved chunk 为 str 或 RetrievedChunk（带 .text）。"""
    return getattr(chunk, "text", chunk)


def retrieval_hit(retrieved_chunks: Iterable, answer: str) -> bool:
    """retrieved chunks 中是否有任一包含 gold answer（原文或归一化后）。"""
    ans_norm = normalize_answer(answer)
    for chunk in retrieved_chunks:
        text = _chunk_text(chunk)
        if answer in text or (ans_norm and ans_norm in normalize_answer(text)):
            return True
    return False


def extra_tokens(phoenix_prompt: str, sliding_prompt: str) -> int:
    """phoenix prompt 相比 sliding prompt 多出的近似 token 数（可正可负）。"""
    return tokenization.count_tokens(phoenix_prompt) - tokenization.count_tokens(
        sliding_prompt
    )
