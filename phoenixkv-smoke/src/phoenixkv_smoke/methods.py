"""四个对比方法（第一版只构造 prompt，**不**调用模型）。

每个方法接收一条样本 dict（见 data_gen 的 schema），返回一个 prompt 字符串。

样本中 full_conversation 的最后一轮就是 recall_question；下面统称该轮之前的
内容为 "history"。各方法的差异只在于"喂给模型的 prompt 如何构造"：

1. full_context          : 完整 history + recall_question
2. sliding_window        : 只保留 prompt 末尾 window_tokens 个 token（早期 anchor 被裁掉）
3. phoenix_no_rehydrate  : 与 sliding_window 完全相同（保留方法名，用于 ablation 对照）
4. phoenix_rehydrate_sim : turn-level chunk -> cold metadata -> 用 recall_question 检索 top_k
                           -> 拼成 [Recovered Memory] / [Recent Context] / [Question]
"""
from __future__ import annotations

import re

from . import chunking, prompting, retrieval, tokenization
from .tokenization import Tokenizer

DEFAULT_WINDOW_TOKENS = 1024
DEFAULT_TOP_K = 3


def _history_turns(sample: dict) -> list[dict]:
    """返回 recall_question 之前的对话轮。

    data_gen 把 recall_question 放在 full_conversation 的最后一轮；这里把它剥掉，
    只留下真正的历史。
    """
    turns = sample["full_conversation"]
    recall = sample["recall_question"]
    if turns and turns[-1].get("content") == recall:
        return turns[:-1]
    return turns


# --- 1. full_context ---------------------------------------------------------

def full_context(sample: dict) -> str:
    history = _history_turns(sample)
    body = prompting.render_turns(history)
    return prompting.with_question(body, sample["recall_question"])


# --- 2. sliding_window -------------------------------------------------------

def sliding_window(
    sample: dict,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    tokenizer: Tokenizer | None = None,
) -> str:
    """构造完整 prompt 后只保留末尾 window_tokens 个 token。"""
    tokenizer = tokenizer or tokenization.default_tokenizer()
    full = full_context(sample)
    return tokenization.keep_last_tokens(full, window_tokens, tokenizer)


# --- 3. phoenix_no_rehydrate （ablation：与 sliding_window 完全一致） ----------

def phoenix_no_rehydrate(
    sample: dict,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    tokenizer: Tokenizer | None = None,
) -> str:
    """ablation 对照：输入与 sliding_window 完全相同（只检索不 rehydrate 的退化情形）。"""
    return sliding_window(sample, window_tokens=window_tokens, tokenizer=tokenizer)


# --- 4. phoenix_rehydrate_sim ------------------------------------------------

def rehydrate_retrieved_chunks(sample: dict, top_k: int = DEFAULT_TOP_K):
    """phoenix_rehydrate_sim 实际检索回来的 chunk（供评测 retrieval_hit 复用）。"""
    history = _history_turns(sample)
    chunks = chunking.turn_level_chunks(history)
    return retrieval.retrieve_top_k(sample["recall_question"], chunks, top_k)


def phoenix_rehydrate_sim(
    sample: dict,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    top_k: int = DEFAULT_TOP_K,
    tokenizer: Tokenizer | None = None,
) -> str:
    tokenizer = tokenizer or tokenization.default_tokenizer()
    history = _history_turns(sample)

    # 1) turn-level chunk + cold metadata（冒烟版：chunk 文本本身即 metadata）
    #    2) 用 recall_question 检索 top_k chunk
    recovered = [rc.text for rc in rehydrate_retrieved_chunks(sample, top_k)]

    # 3) recent context = history 末尾 window_tokens 个 token（与 sliding_window 同口径）
    body = prompting.render_turns(history)
    recent_context = tokenization.keep_last_tokens(body, window_tokens, tokenizer)

    # 4) 拼成三段式 prompt：把 recovered 放在最前面
    return prompting.rehydrate_prompt(recovered, recent_context, sample["recall_question"])


# --- 5. phoenix_rehydrate_structured (v3) ------------------------------------

def _extract_candidates(text: str, anchor_type: str) -> list[str]:
    """从 chunk 文本中提取 anchor_type 对应的候选值。"""
    import re
    if anchor_type == "number":
        return re.findall(r"\b\d{3,}\b", text)
    if anchor_type == "date":
        return re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    if anchor_type == "code_symbol":
        snake = re.findall(r"\b[a-z_][a-z0-9_]{3,}\b", text.lower())
        camel = re.findall(r"\b[a-z]+(?:[A-Z][a-z]+)+\b", text)
        return list(set(snake + camel))
    if anchor_type == "entity":
        # 专有名词：连续的大写开头词
        return re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
    if anchor_type == "preference":
        prefs = re.findall(r"\b(?:oat milk|soy milk|no sugar|extra hot|decaf|espresso|iced|hot)\b", text, re.I)
        return list(set(p.lower() for p in prefs))
    return []


def rehydrate_structured_chunks(sample: dict, top_k: int = DEFAULT_TOP_K):
    """phoenix_rehydrate_structured 的 typed retrieval 结果（供评测复用）。"""
    history = _history_turns(sample)
    chunks = chunking.turn_level_chunks(history)
    anchor_type = sample.get("anchor_type", "unknown")
    # turn_ids = chunk 下标（即对话轮下标，去掉最后一轮 recall）
    turn_ids = list(range(len(chunks)))
    return retrieval.retrieve_top_k_typed(
        sample["recall_question"], chunks, anchor_type, top_k,
        chunk_turn_ids=turn_ids,
    )


def phoenix_rehydrate_structured(
    sample: dict,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    top_k: int = DEFAULT_TOP_K,
    tokenizer: Tokenizer | None = None,
) -> str:
    """v3 结构化 rehydrate：typed retrieval + 结构化 recovered memory + 明确指令。"""
    tokenizer = tokenizer or tokenization.default_tokenizer()
    history = _history_turns(sample)
    anchor_type = sample.get("anchor_type", "unknown")

    # typed retrieval
    retrieved = rehydrate_structured_chunks(sample, top_k)

    # 构建结构化 memory entries
    memory_entries = []
    for rc in retrieved:
        turn_id = rc.chunk_id  # chunk_id = turn 下标
        candidates = _extract_candidates(rc.text, anchor_type)
        memory_entries.append({
            "turn_id": turn_id,
            "type": anchor_type,
            "candidates": candidates,
            "text": rc.text,
        })

    # recent context
    body = prompting.render_turns(history)
    recent_context = tokenization.keep_last_tokens(body, window_tokens, tokenizer)

    return prompting.rehydrate_structured_prompt(
        memory_entries, recent_context, sample["recall_question"]
    )


# --- 6. phoenix_rehydrate_type_adaptive (v4) ---------------------------------

# code_symbol 过滤词：不是真正的代码符号
_CODE_SYMBOL_NOISE = {
    "function", "utility", "parser", "helper", "method", "understood",
    "called", "key", "module", "different", "related", "logic",
    "also", "there", "another", "worth", "noting", "separate",
    "specific", "important", "note", "by", "the", "way",
    "a", "an", "the", "in", "our", "repo", "codebase",
    "context", "earlier", "mentioned", "first", "initial",
}

_PREFERENCE_VALUE_RE = re.compile(
    r"\b(oat milk|soy milk|no sugar|extra hot|decaf only|decaf|iced with lemon|"
    r"iced|hot|double espresso|no foam|espresso|latte|cappuccino|americano|mocha)\b",
    re.IGNORECASE,
)


def _filter_code_symbols(candidates: list[str]) -> list[str]:
    """过滤 code_symbol candidates，只保留合法的代码符号（snake_case / camelCase）。"""
    filtered = []
    for c in candidates:
        c_lower = c.lower().strip()
        if c_lower in _CODE_SYMBOL_NOISE:
            continue
        # 必须包含下划线（snake_case）或大写字母（camelCase），且长度 > 3
        if ("_" in c and len(c) > 3) or (re.search(r"[A-Z]", c) and len(c) > 3):
            filtered.append(c)
    return filtered


def _extract_preference(text: str) -> str:
    """从偏好句中提取偏好值。"""
    m = _PREFERENCE_VALUE_RE.search(text)
    return m.group(0).lower() if m else ""


def phoenix_rehydrate_type_adaptive(
    sample: dict,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    top_k: int = DEFAULT_TOP_K,
    tokenizer: Tokenizer | None = None,
) -> str:
    """v4 类型自适应 rehydrate：typed retrieval + 按类型定制 memory format。"""
    tokenizer = tokenizer or tokenization.default_tokenizer()
    history = _history_turns(sample)
    anchor_type = sample.get("anchor_type", "unknown")

    retrieved = rehydrate_structured_chunks(sample, top_k)

    memory_entries = []
    for rc in retrieved:
        turn_id = rc.chunk_id
        if anchor_type == "preference":
            # preference-specific: 提取偏好值
            memory_entries.append({
                "turn_id": turn_id,
                "type": "user_preference",
                "preference_statement": rc.text,
                "answer_candidate": _extract_preference(rc.text),
                "text": rc.text,
                "candidates": [],
            })
        elif anchor_type == "code_symbol":
            # code_symbol: 过滤噪声词
            candidates = _extract_candidates(rc.text, anchor_type)
            filtered = _filter_code_symbols(candidates)
            memory_entries.append({
                "turn_id": turn_id,
                "type": anchor_type,
                "candidates": filtered,
                "text": rc.text,
            })
        else:
            # number/date/entity: v3 structured format
            candidates = _extract_candidates(rc.text, anchor_type)
            memory_entries.append({
                "turn_id": turn_id,
                "type": anchor_type,
                "candidates": candidates,
                "text": rc.text,
            })

    body = prompting.render_turns(history)
    recent_context = tokenization.keep_last_tokens(body, window_tokens, tokenizer)

    return prompting.rehydrate_type_adaptive_prompt(
        memory_entries, recent_context, sample["recall_question"], anchor_type, mode="full"
    )


def phoenix_rehydrate_type_adaptive_no_candidate(
    sample: dict,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    top_k: int = DEFAULT_TOP_K,
    tokenizer: Tokenizer | None = None,
) -> str:
    """v4 ablation: type-adaptive format 但不输出 extracted_candidates / answer_candidate。"""
    tokenizer = tokenizer or tokenization.default_tokenizer()
    history = _history_turns(sample)
    anchor_type = sample.get("anchor_type", "unknown")
    retrieved = rehydrate_structured_chunks(sample, top_k)

    memory_entries = []
    for rc in retrieved:
        turn_id = rc.chunk_id
        if anchor_type == "preference":
            memory_entries.append({
                "turn_id": turn_id, "type": "user_preference",
                "preference_statement": rc.text,
                "answer_candidate": _extract_preference(rc.text),
                "text": rc.text, "candidates": [],
            })
        else:
            memory_entries.append({
                "turn_id": turn_id, "type": anchor_type,
                "candidates": _extract_candidates(rc.text, anchor_type),
                "text": rc.text,
            })

    body = prompting.render_turns(history)
    recent_context = tokenization.keep_last_tokens(body, window_tokens, tokenizer)
    return prompting.rehydrate_type_adaptive_prompt(
        memory_entries, recent_context, sample["recall_question"], anchor_type, mode="no_candidate"
    )


def phoenix_rehydrate_type_adaptive_candidate_only(
    sample: dict,
    window_tokens: int = DEFAULT_WINDOW_TOKENS,
    top_k: int = DEFAULT_TOP_K,
    tokenizer: Tokenizer | None = None,
) -> str:
    """v4 ablation: 只输出 turn_id + type + candidates，不输出原始 text。"""
    tokenizer = tokenizer or tokenization.default_tokenizer()
    history = _history_turns(sample)
    anchor_type = sample.get("anchor_type", "unknown")
    retrieved = rehydrate_structured_chunks(sample, top_k)

    memory_entries = []
    for rc in retrieved:
        turn_id = rc.chunk_id
        if anchor_type == "preference":
            memory_entries.append({
                "turn_id": turn_id, "type": "user_preference",
                "preference_statement": rc.text,
                "answer_candidate": _extract_preference(rc.text),
                "text": rc.text, "candidates": [],
            })
        elif anchor_type == "code_symbol":
            candidates = _extract_candidates(rc.text, anchor_type)
            filtered = _filter_code_symbols(candidates)
            memory_entries.append({
                "turn_id": turn_id, "type": anchor_type,
                "candidates": filtered, "text": rc.text,
            })
        else:
            memory_entries.append({
                "turn_id": turn_id, "type": anchor_type,
                "candidates": _extract_candidates(rc.text, anchor_type),
                "text": rc.text,
            })

    body = prompting.render_turns(history)
    recent_context = tokenization.keep_last_tokens(body, window_tokens, tokenizer)
    return prompting.rehydrate_type_adaptive_prompt(
        memory_entries, recent_context, sample["recall_question"], anchor_type, mode="candidate_only"
    )


# 方法名 -> 可调用对象（供后续 run_experiment 遍历）
METHODS = {
    "full_context": full_context,
    "sliding_window": sliding_window,
    "phoenix_no_rehydrate": phoenix_no_rehydrate,
    "phoenix_rehydrate_sim": phoenix_rehydrate_sim,
    "phoenix_rehydrate_structured": phoenix_rehydrate_structured,
    "phoenix_rehydrate_type_adaptive": phoenix_rehydrate_type_adaptive,
    "phoenix_rehydrate_type_adaptive_no_candidate": phoenix_rehydrate_type_adaptive_no_candidate,
    "phoenix_rehydrate_type_adaptive_candidate_only": phoenix_rehydrate_type_adaptive_candidate_only,
}
