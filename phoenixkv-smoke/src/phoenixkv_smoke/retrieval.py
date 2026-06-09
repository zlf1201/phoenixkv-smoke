"""检索：cold metadata retrieval 模拟。

第一版用 sklearn 的 TfidfVectorizer + cosine_similarity。
第二版增加 typed retrieval：结合 anchor_type 的结构化 metadata 匹配 + earliest boost。

主接口：
    retrieve_top_k(query, chunks, k) -> list[RetrievedChunk]
    retrieve_top_k_typed(query, chunks, anchor_type, k, chunk_turn_ids=None)
        -> list[RetrievedChunk]

中英文都能用：默认 TfidfVectorizer 的分词器对中文（无空格）无能为力，因此这里用一个
自定义 analyzer——英文/数字按词切分，中文按字（unigram）+ 邻接字（bigram）切分。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 英文/数字词 + 中日韩统一表意文字
_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[一-鿿]")


@dataclass
class RetrievedChunk:
    chunk_id: int
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


def _analyze(text: str) -> list[str]:
    """混合 analyzer：英文/数字词 + 中文 unigram + 中文 bigram。"""
    tokens = _WORD_RE.findall(text.lower())
    cjk = _CJK_RE.findall(text)
    tokens.extend(cjk)  # 中文单字
    tokens.extend(cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1))  # 中文邻接字
    return tokens


def retrieve_top_k(query: str, chunks: list[str], k: int) -> list[RetrievedChunk]:
    """返回与 query 最相关的前 k 个 chunk（按 cosine 相似度降序）。

    - chunks 为空时返回空列表。
    - k 大于 chunk 数时返回全部。
    - 相似度相同则按 chunk_id 升序（稳定）。
    """
    if not chunks:
        return []
    if k <= 0:
        return []

    vectorizer = TfidfVectorizer(analyzer=_analyze)
    try:
        matrix = vectorizer.fit_transform(chunks)
        query_vec = vectorizer.transform([query])
        sims = cosine_similarity(query_vec, matrix)[0]
        scores = [float(s) for s in sims]
    except ValueError:
        # 词表为空（所有 chunk 都没有可分词内容）：退化为全 0 分。
        scores = [0.0] * len(chunks)

    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    return [
        RetrievedChunk(chunk_id=i, text=chunks[i], score=scores[i])
        for i in order[:k]
    ]


# =============================================================================
# v3: Typed retrieval
# =============================================================================

# query 中表示"最早/最初"的关键词
_EARLY_KEYWORDS_RE = re.compile(
    r"\b(earliest|original|first|initial|beginning|start|at the very start|"
    r"最开始|最初|一开始|之前|刚才|首先|第一次)\b",
    re.IGNORECASE,
)

# 各 anchor_type 的识别模式
_NUMBER_RE = re.compile(r"\b\d{3,}\b")                  # 3+ 位数字
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")         # ISO date
_CODE_SYMBOL_RE = re.compile(r"\b[a-z_][a-z0-9_]{3,}\b") # snake_case
_CAMEL_CASE_RE = re.compile(r"\b[a-z]+(?:[A-Z][a-z]+)+\b") # camelCase
_ENTITY_KEYWORDS = {"company", "firm", "work at", "employed", "called", "place"}
_PREFERENCE_KEYWORDS = {
    "coffee", "oat milk", "soy milk", "espresso", "decaf", "sugar",
    "latte", "cappuccino", "americano", "mocha", "iced", "hot",
}


def extract_chunk_metadata(text: str) -> dict:
    """从 chunk 文本中提取结构化 metadata（用于 typed matching）。"""
    text_lower = text.lower()
    return {
        "numbers": _NUMBER_RE.findall(text),
        "dates": _DATE_RE.findall(text),
        "code_symbols": list(set(
            _CODE_SYMBOL_RE.findall(text_lower) + _CAMEL_CASE_RE.findall(text)
        )),
        "has_entity_keywords": any(kw in text_lower for kw in _ENTITY_KEYWORDS),
        "has_preference_keywords": any(kw in text_lower for kw in _PREFERENCE_KEYWORDS),
    }


def _typed_match_score(anchor_type: str, metadata: dict) -> float:
    """根据 anchor_type 和 chunk metadata 计算类型匹配加分。"""
    if anchor_type == "number":
        return 0.15 if metadata.get("numbers") else 0.0
    if anchor_type == "date":
        return 0.15 if metadata.get("dates") else 0.0
    if anchor_type == "code_symbol":
        syms = metadata.get("code_symbols", [])
        return 0.20 if syms else 0.0
    if anchor_type == "entity":
        return 0.15 if metadata.get("has_entity_keywords") else 0.0
    if anchor_type == "preference":
        return 0.15 if metadata.get("has_preference_keywords") else 0.0
    return 0.0


def _earliest_boost(query: str, turn_id: int, total_turns: int) -> float:
    """如果 query 包含"最早"类关键词，越早的 turn 获得越高的 boost。"""
    if not _EARLY_KEYWORDS_RE.search(query):
        return 0.0
    if total_turns <= 1:
        return 0.1
    # turn_id=0 -> boost=0.1, turn_id=max -> boost=0
    return 0.1 * (1.0 - turn_id / (total_turns - 1))


def retrieve_top_k_typed(
    query: str,
    chunks: list[str],
    anchor_type: str,
    k: int,
    chunk_turn_ids: list[int] | None = None,
) -> list[RetrievedChunk]:
    """v3 typed retrieval：TF-IDF + type matching + earliest boost。

    final_score = tfidf_score + typed_match_score + earliest_boost

    - anchor_type: 用于选择 typed_match_score 的策略
    - chunk_turn_ids: 每个 chunk 在对话中的 turn 下标（用于 earliest_boost）
    """
    if not chunks:
        return []
    if k <= 0:
        return []

    # TF-IDF base scores
    vectorizer = TfidfVectorizer(analyzer=_analyze)
    try:
        matrix = vectorizer.fit_transform(chunks)
        query_vec = vectorizer.transform([query])
        sims = cosine_similarity(query_vec, matrix)[0]
        tfidf_scores = [float(s) for s in sims]
    except ValueError:
        tfidf_scores = [0.0] * len(chunks)

    total_turns = len(chunks)
    if chunk_turn_ids is None:
        chunk_turn_ids = list(range(total_turns))

    # 计算 final scores
    results: list[RetrievedChunk] = []
    for i, (chunk_text, tfidf) in enumerate(zip(chunks, tfidf_scores)):
        metadata = extract_chunk_metadata(chunk_text)
        t_match = _typed_match_score(anchor_type, metadata)
        e_boost = _earliest_boost(query, chunk_turn_ids[i], total_turns)
        final_score = tfidf + t_match + e_boost
        results.append(RetrievedChunk(
            chunk_id=i,
            text=chunk_text,
            score=round(final_score, 6),
            metadata=metadata,
        ))

    results.sort(key=lambda rc: (-rc.score, rc.chunk_id))
    return results[:k]
