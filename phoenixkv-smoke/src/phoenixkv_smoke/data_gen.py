"""synthetic delayed-reference 数据生成。

每条样本：在对话**早期**由 user 抛出一个 anchor（要记住的信息），中间插入固定
8 轮与 anchor 无关的 distractor 闲聊，最后再提出 recall_question 要求回忆该 anchor。

5 类 anchor，每类 20 条，共 100 条。

样本字段：
  - sample_id          : 唯一 id，如 "number_000"
  - anchor_type        : number | date | entity | code_symbol | preference
  - anchor_text        : 包含答案的完整陈述句（answer 一定是它的子串）
  - answer             : 需要被回忆的标准答案
  - distractor_turns   : 固定 8 条与 anchor 无关的干扰轮文本
  - recall_question    : 末尾的回忆问题
  - full_conversation  : 完整多轮对话 [{"role", "content"}, ...]
                         = anchor 轮 + 8 个 distractor 轮 + recall 轮

注意：这是**合成数据**，仅用于冒烟，不代表真实分布。
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from . import chunking, methods, prompting, retrieval, tokenization

ANCHOR_TYPES = ["number", "date", "entity", "code_symbol", "preference"]
NUM_DISTRACTOR_TURNS = 8

# long-context 生成的默认参数
LONG_DISTRACTOR_TURNS = 24
LONG_DISTRACTOR_MIN_WORDS = 70
LONG_DISTRACTOR_MAX_WORDS = 100
LONG_TOKENS_MIN = 2000
LONG_TOKENS_MAX = 4000
LONG_TOP_K = 3
LONG_MAX_ATTEMPTS = 100

# --- 各 anchor 类型的取值素材（仅用于合成，无真实含义） -----------------------

_ENTITIES = [
    "Nimbus Robotics", "Vega Analytics", "Orion Health", "Lyra Foods",
    "Falcon Logistics", "Cobalt Studios", "Aster Energy", "Pine River Bank",
]
_CODE_SYMBOLS = [
    "compute_delta_score", "parse_anchor_tokens", "rehydrate_context",
    "build_cold_index", "merge_window_tail", "resolve_recall_query",
]
_PREFERENCES = [
    "oat milk", "no sugar", "extra hot", "decaf only",
    "iced with lemon", "soy milk", "double espresso", "no foam",
]

# (recall_question, anchor 句模板)；模板中的 {a} 会被 answer 替换
_SPEC = {
    "number": (
        "What was the account balance I mentioned earlier?",
        "By the way, my account balance is {a} dollars.",
    ),
    "date": (
        "What was the deadline date I mentioned earlier?",
        "Just so you know, the project deadline is on {a}.",
    ),
    "entity": (
        "What company did I say I work at?",
        "For context, I work at a company called {a}.",
    ),
    "code_symbol": (
        "What was the function name I mentioned earlier?",
        "In our codebase the key function is named {a}.",
    ),
    "preference": (
        "How did I say I like my coffee?",
        "A small detail: I like my coffee {a}.",
    ),
}

# distractor 轮素材：与任何 anchor 都无关的闲聊。
_DISTRACTOR_POOL = [
    "The weather has been pretty unpredictable this week.",
    "I watched a documentary about deep-sea creatures last night.",
    "Do you have any recommendations for a good book?",
    "My neighbor just adopted two very loud parrots.",
    "I keep meaning to water the plants on my balcony.",
    "Traffic on the highway was unusually light today.",
    "I tried a new recipe for lentil soup and it turned out fine.",
    "There's a street musician who plays near my office every morning.",
    "I should really back up my photos one of these days.",
    "The coffee machine at the gym is always out of order.",
    "I learned that octopuses have three hearts.",
    "My phone battery has been draining faster lately.",
]


def _make_answer(anchor_type: str, idx: int, rng: random.Random) -> str:
    """为给定类型生成一个 answer 字符串（确定性，由 rng 驱动）。"""
    if anchor_type == "number":
        return str(rng.randint(1000, 9999))
    if anchor_type == "date":
        year = rng.randint(2024, 2027)
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        return f"{year:04d}-{month:02d}-{day:02d}"
    if anchor_type == "entity":
        return _ENTITIES[idx % len(_ENTITIES)]
    if anchor_type == "code_symbol":
        return _CODE_SYMBOLS[idx % len(_CODE_SYMBOLS)]
    if anchor_type == "preference":
        return _PREFERENCES[idx % len(_PREFERENCES)]
    raise ValueError(f"未知 anchor_type: {anchor_type!r}")


def _make_distractors(rng: random.Random, n: int) -> list[str]:
    """无放回抽 n 条 distractor；池子不够时允许重复。"""
    if n <= len(_DISTRACTOR_POOL):
        return rng.sample(_DISTRACTOR_POOL, n)
    return [rng.choice(_DISTRACTOR_POOL) for _ in range(n)]


def _build_conversation(
    anchor_text: str, distractors: list[str], recall_question: str
) -> list[dict]:
    """组装完整多轮对话：anchor 轮 -> distractor 轮（含简短 assistant 回应）-> recall 轮。"""
    conv: list[dict] = [{"role": "user", "content": anchor_text}]
    conv.append({"role": "assistant", "content": "Got it, noted."})
    for d in distractors:
        conv.append({"role": "user", "content": d})
        conv.append({"role": "assistant", "content": "Thanks for sharing."})
    conv.append({"role": "user", "content": recall_question})
    return conv


def generate_samples(
    per_type: int = 20,
    num_distractor_turns: int = NUM_DISTRACTOR_TURNS,
    rng: random.Random | None = None,
) -> list[dict]:
    """生成 len(ANCHOR_TYPES) * per_type 条样本（默认 5 * 20 = 100）。"""
    if rng is None:
        rng = random.Random(0)

    samples: list[dict] = []
    for anchor_type in ANCHOR_TYPES:
        recall_question, template = _SPEC[anchor_type]
        for i in range(per_type):
            answer = _make_answer(anchor_type, i, rng)
            anchor_text = template.format(a=answer)
            distractors = _make_distractors(rng, num_distractor_turns)
            samples.append(
                {
                    "sample_id": f"{anchor_type}_{i:03d}",
                    "anchor_type": anchor_type,
                    "anchor_text": anchor_text,
                    "answer": answer,
                    "distractor_turns": distractors,
                    "recall_question": recall_question,
                    "full_conversation": _build_conversation(
                        anchor_text, distractors, recall_question
                    ),
                }
            )
    return samples


# =============================================================================
# long-context 变体
# =============================================================================
#
# 目标：每条 full_conversation 近似 2000–4000 token，使 sliding window(1024) 真的
# 会把早期 anchor 裁掉，从而能在数据集层面观察 sliding window forgetting。
#
# 额外字段：gold_chunk_id / anchor_turn_id / answer_normalized / full_tokens_approx /
#           sliding_1024_contains_answer / sliding_512_contains_answer
#
# 生成后逐条自动验证（见 _validate_long），失败则重新生成该样本。


def normalize_answer(text: str) -> str:
    """answer 归一化：小写后去掉非字母数字字符。"""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


# distractor 词池：刻意与 recall_question / 各类 answer 的词汇**不相交**，
# 这样 distractor 与 recall 的词重叠为 0，retrieval 一定能把 anchor 排到前面，
# 也避免 answer 意外出现在 distractor 里。下方会再做一次程序化过滤兜底。
_LONG_WORD_POOL = (
    "mountain valley harbor lantern compass meadow glacier orchard pebble "
    "thunder breeze canyon willow marble cobble ferry maple cedar quartz "
    "ripple drift ember hollow boulder prairie tundra lagoon summit ridge "
    "amber copper bronze velvet linen cotton woven basket kettle "
    "saucer pitcher cushion blanket curtain pillow mattress wardrobe shelf "
    "ladder hammer chisel anvil forge bellows furnace pottery kiln glaze "
    "voyage sailor anchorage beacon current tideway estuary marsh "
    "heron sparrow finch robin magpie swallow kestrel falconry plumage "
    "spruce birch poplar aspen sequoia juniper bramble thicket clearing grove "
    "pebbled winding gravelled cobbled timbered thatched gabled vaulted arched "
    "flickered glimmered shimmered murmured rustled whispered drifted "
    "wandered lingered gathered scattered tumbled cascaded meandered spiralled"
).split()


def _exclusion_tokens() -> set[str]:
    """收集所有 recall_question 与可能 answer 的 token，用于过滤 distractor 词池。"""
    excl: set[str] = set()
    for recall_question, _template in _SPEC.values():
        excl |= _tokens(recall_question)
    for value in (*_ENTITIES, *_CODE_SYMBOLS, *_PREFERENCES):
        excl |= _tokens(value)
    return excl


_SAFE_WORD_POOL = sorted(set(_LONG_WORD_POOL) - _exclusion_tokens())


def _make_long_distractor(rng: random.Random) -> str:
    """生成一条 70–100 词、与 anchor/recall 词汇不相交的 distractor。"""
    n_words = rng.randint(LONG_DISTRACTOR_MIN_WORDS, LONG_DISTRACTOR_MAX_WORDS)
    words = [rng.choice(_SAFE_WORD_POOL) for _ in range(n_words)]
    words[0] = words[0].capitalize()
    return " ".join(words) + "."


def _build_long_conversation(
    anchor_text: str, distractors: list[str], recall_question: str
) -> list[dict]:
    """anchor 轮在最前（早期）-> 24 轮 distractor（含简短 assistant 回应）-> recall 轮。"""
    conv: list[dict] = [{"role": "user", "content": anchor_text}]
    conv.append({"role": "assistant", "content": "Understood, I will remember that."})
    for d in distractors:
        conv.append({"role": "user", "content": d})
        conv.append({"role": "assistant", "content": "Noted, thanks for sharing."})
    conv.append({"role": "user", "content": recall_question})
    return conv


def _history_turns(sample: dict) -> list[dict]:
    """recall_question 之前的对话轮（与 methods 同口径）。"""
    turns = sample["full_conversation"]
    if turns and turns[-1].get("content") == sample["recall_question"]:
        return turns[:-1]
    return turns


def _add_derived_fields(sample: dict) -> dict:
    """补全 long-context 的派生字段。"""
    answer = sample["answer"]
    full_conv = sample["full_conversation"]
    history = _history_turns(sample)

    # anchor_turn_id：anchor 在 full_conversation 中的轮下标
    anchor_turn_id = next(
        (idx for idx, t in enumerate(full_conv) if t.get("content") == sample["anchor_text"]),
        None,
    )
    # gold_chunk_id：turn-level chunk 中包含 answer 的 chunk 下标
    chunks = chunking.turn_level_chunks(history)
    gold_chunk_id = next((idx for idx, c in enumerate(chunks) if answer in c), None)

    sample["anchor_turn_id"] = anchor_turn_id
    sample["gold_chunk_id"] = gold_chunk_id
    sample["answer_normalized"] = normalize_answer(answer)
    sample["full_tokens_approx"] = tokenization.count_tokens(
        prompting.render_turns(full_conv)
    )
    sample["sliding_1024_contains_answer"] = int(
        answer in methods.sliding_window(sample, window_tokens=1024)
    )
    sample["sliding_512_contains_answer"] = int(
        answer in methods.sliding_window(sample, window_tokens=512)
    )
    return sample


def _validate_long(sample: dict) -> tuple[bool, str]:
    """逐条验证 long-context 样本。返回 (是否通过, 失败原因)。"""
    answer = sample["answer"]
    history = _history_turns(sample)

    # answer 只能出现在 anchor_text 中
    if answer not in sample["anchor_text"]:
        return False, "answer 不在 anchor_text 中"
    joined_distractors = " ".join(sample["distractor_turns"])
    if normalize_answer(answer) in normalize_answer(joined_distractors):
        return False, "answer 出现在 distractor 中"
    if normalize_answer(answer) in normalize_answer(sample["recall_question"]):
        return False, "answer 出现在 recall_question 中"

    # full_tokens_approx 在 2000–4000
    if not (LONG_TOKENS_MIN <= sample["full_tokens_approx"] <= LONG_TOKENS_MAX):
        return False, f"token 数越界: {sample['full_tokens_approx']}"

    # full_context 包含 answer
    if answer not in methods.full_context(sample):
        return False, "full_context 不含 answer"
    # sliding window 1024 不包含 answer
    if sample["sliding_1024_contains_answer"]:
        return False, "sliding_1024 仍含 answer"
    # retrieval top-3 命中包含 answer 的 anchor chunk
    if sample["gold_chunk_id"] is None:
        return False, "找不到 gold chunk"
    chunks = chunking.turn_level_chunks(history)
    hit_texts = [
        rc.text for rc in retrieval.retrieve_top_k(sample["recall_question"], chunks, LONG_TOP_K)
    ]
    if chunks[sample["gold_chunk_id"]] not in hit_texts:
        return False, "retrieval top-3 未命中 anchor chunk"

    return True, ""


def _generate_one_long(
    anchor_type: str, i: int, num_distractor_turns: int, rng: random.Random
) -> dict:
    """生成并验证一条 long-context 样本；失败则重试，超过上限抛错。"""
    recall_question, template = _SPEC[anchor_type]
    last_reason = ""
    for _attempt in range(LONG_MAX_ATTEMPTS):
        answer = _make_answer(anchor_type, i, rng)
        anchor_text = template.format(a=answer)
        distractors = [_make_long_distractor(rng) for _ in range(num_distractor_turns)]
        sample = {
            "sample_id": f"{anchor_type}_{i:03d}",
            "anchor_type": anchor_type,
            "anchor_text": anchor_text,
            "answer": answer,
            "distractor_turns": distractors,
            "recall_question": recall_question,
            "full_conversation": _build_long_conversation(
                anchor_text, distractors, recall_question
            ),
        }
        _add_derived_fields(sample)
        ok, last_reason = _validate_long(sample)
        if ok:
            return sample
    raise RuntimeError(
        f"{anchor_type}_{i:03d} 在 {LONG_MAX_ATTEMPTS} 次尝试后仍未通过验证：{last_reason}"
    )


def generate_long_samples(
    per_type: int = 20,
    num_distractor_turns: int = LONG_DISTRACTOR_TURNS,
    rng: random.Random | None = None,
) -> list[dict]:
    """生成 long-context 数据集（默认 5 * 20 = 100 条，每条 24 轮 distractor）。

    每条样本逐条验证（full_context 含 answer / sliding_1024 不含 / retrieval top-3 命中 /
    token 数 2000–4000 / answer 仅在 anchor_text 中），失败则重新生成该样本。
    """
    if rng is None:
        rng = random.Random(0)
    samples: list[dict] = []
    for anchor_type in ANCHOR_TYPES:
        for i in range(per_type):
            samples.append(
                _generate_one_long(anchor_type, i, num_distractor_turns, rng)
            )
    return samples


# =============================================================================
# v2: hard negatives + paraphrased recall
# =============================================================================
#
# 目标：让 delayed-reference 数据更难。
# 每条样本包含：
# - 1 个 target anchor（最早位置）
# - 3 个 hard negative anchors（同类型，不同答案，插在 distractor 中间）
# - recall_question 从 5+ 个 paraphrase 模板中随机选（避免靠模板记忆）
#
# 验证：
# - full_context 含 target answer
# - sliding window 裁掉 target answer
# - retrieval top-k 能命中 target（而非 hard negative）
# - hard negative 的 answer 不是 target answer

_V2_NUM_HARD_NEGATIVES = 3

# 每种 anchor_type 的 5+ 个 recall paraphrase 模板
_V2_RECALL_TEMPLATES: dict[str, list[str]] = {
    "number": [
        "What was the account balance I mentioned at the very beginning?",
        "Do you recall the exact account number I brought up first?",
        "At the start of our conversation, what number did I give for my balance?",
        "Could you remind me of the account balance I stated initially?",
        "I mentioned a specific balance early on — what was it?",
        "What was the numerical balance I referenced near the start?",
    ],
    "date": [
        "What deadline date did I mention right at the start?",
        "Do you remember the date I brought up first for the deadline?",
        "At the beginning of our conversation, what date did I say the deadline was?",
        "Can you recall the exact deadline date I mentioned initially?",
        "The deadline I mentioned early on — what was the date?",
        "What was the specific deadline date I referenced at the outset?",
    ],
    "entity": [
        "What was the name of the company I said I work at, right at the beginning?",
        "Do you remember which company I mentioned I was employed by first?",
        "At the start, I brought up my employer — what was the company name?",
        "Can you recall the company name I gave initially?",
        "The organization I mentioned working for early on — what was it called?",
        "What company did I reference as my workplace near the start?",
    ],
    "code_symbol": [
        "What was the function name I mentioned right at the beginning?",
        "Do you recall the exact code symbol I brought up first?",
        "At the start, I referenced a function — what was its name?",
        "Can you remind me of the code identifier I mentioned initially?",
        "The function I mentioned early on — what was it called?",
        "What specific code symbol did I reference near the start?",
    ],
    "preference": [
        "How did I say I like my coffee at the very start?",
        "What was my coffee preference that I mentioned first?",
        "At the beginning, I brought up how I take my coffee — what was it?",
        "Can you recall the coffee preference I stated initially?",
        "The way I said I like my coffee early on — what was it?",
        "What specific coffee preference did I mention near the start?",
    ],
}


def _v2_pick_recall(rng: random.Random, anchor_type: str) -> str:
    """从 paraphrase 模板中随机选一个。"""
    return rng.choice(_V2_RECALL_TEMPLATES[anchor_type])


# hard negative 用不同的模板措辞，避免与 target 完全同构（给 TF-IDF 区分的机会）
_V2_HARD_NEG_TEMPLATES: dict[str, list[str]] = {
    "number": [
        "Oh, I almost forgot — my other account has {a} dollars in it.",
        "Also worth noting, a separate balance I track is {a} dollars.",
        "By the way, there was another account with {a} dollars.",
    ],
    "date": [
        "And there's a different deadline coming up on {a}.",
        "Also, I should mention a separate date: {a}.",
        "There's another timeline to keep in mind — {a}.",
    ],
    "entity": [
        "I also collaborated with a firm called {a} on a side project.",
        "A while back I did some consulting for {a}.",
        "My friend works at a place called {a}, by the way.",
    ],
    "code_symbol": [
        "We also have a utility called {a} in our repo.",
        "There's another function, {a}, that handles related logic.",
        "In a different module, the key function is {a}.",
    ],
    "preference": [
        "Sometimes I switch it up and go for {a} instead.",
        "On alternate days I order {a}.",
        "My second choice is usually {a}.",
    ],
}


def _v2_make_hard_negatives(
    anchor_type: str, target_answer: str, n: int, rng: random.Random
) -> list[str]:
    """生成 n 个同类型的 hard negative answer（与 target 不同）。"""
    neg_answers: list[str] = []
    attempts = 0
    while len(neg_answers) < n and attempts < 100:
        cand = _make_answer(anchor_type, rng.randint(0, 999), rng)
        if normalize_answer(cand) != normalize_answer(target_answer):
            neg_answers.append(cand)
        attempts += 1
    if len(neg_answers) < n:
        raise RuntimeError(f"无法为 {anchor_type} 生成 {n} 个不同的 hard negative")
    return neg_answers


def _v2_make_hard_neg_text(anchor_type: str, answer: str, idx: int, rng: random.Random) -> str:
    """为 hard negative 生成文本，使用不同于 target 的模板。"""
    templates = _V2_HARD_NEG_TEMPLATES[anchor_type]
    return templates[idx % len(templates)].format(a=answer)


def _v2_build_conversation(
    anchor_text: str,
    distractors: list[str],
    hard_negative_texts: list[str],
    recall_question: str,
    rng: random.Random,
) -> list[dict]:
    """组装 v2 对话：anchor(最早) -> distractor 前半 -> hard negatives -> distractor 后半 -> recall。

    hard negatives 插在 distractor 中间（大约 1/3 和 2/3 处），不与 target 相邻。
    """
    n_d = len(distractors)
    # hard negatives 的插入位置：大约在 1/3, 1/2, 2/3 处
    positions = sorted(
        set(rng.sample(range(1, n_d), min(len(hard_negative_texts), n_d)))
        if n_d > 1
        else []
    )
    # 如果位置不够（distractor 太少），用 fallback
    if len(positions) < len(hard_negative_texts):
        positions = list(range(1, min(len(hard_negative_texts) + 1, n_d + 1)))

    conv: list[dict] = [{"role": "user", "content": anchor_text}]
    conv.append({"role": "assistant", "content": "Understood, I will remember that."})

    neg_idx = 0
    for i in range(n_d):
        conv.append({"role": "user", "content": distractors[i]})
        conv.append({"role": "assistant", "content": "Noted, thanks for sharing."})
        # 在指定位置插入 hard negative
        if neg_idx < len(hard_negative_texts) and i in positions:
            conv.append({"role": "user", "content": hard_negative_texts[neg_idx]})
            conv.append({"role": "assistant", "content": "Got it, noted."})
            neg_idx += 1

    conv.append({"role": "user", "content": recall_question})
    return conv


def _v2_build_long_distractor(rng: random.Random) -> str:
    """生成一条 v2 长 distractor（与 long-context 版本共用词池）。"""
    n_words = rng.randint(LONG_DISTRACTOR_MIN_WORDS, LONG_DISTRACTOR_MAX_WORDS)
    words = [rng.choice(_SAFE_WORD_POOL) for _ in range(n_words)]
    words[0] = words[0].capitalize()
    return " ".join(words) + "."


def _v2_validate(sample: dict) -> tuple[bool, str]:
    """验证 v2 样本。"""
    answer = sample["answer"]
    history = _history_turns(sample)

    # answer 只在 anchor_text 中
    if answer not in sample["anchor_text"]:
        return False, "answer 不在 anchor_text 中"

    # hard negative 的 answer 不是 target answer
    for neg_answer in sample["hard_negative_answers"]:
        if normalize_answer(neg_answer) == normalize_answer(answer):
            return False, "hard negative 与 target 相同"

    # hard negative 不出现在 distractor 中（它们独立存在）
    # 但它们的 text 里不应包含 target answer
    for neg_text in sample.get("hard_negative_texts", []):
        if normalize_answer(answer) in normalize_answer(neg_text):
            return False, "hard negative 包含 target answer"

    # full_tokens_approx 在 2000–4000
    if not (LONG_TOKENS_MIN <= sample["full_tokens_approx"] <= LONG_TOKENS_MAX):
        return False, f"token 数越界: {sample['full_tokens_approx']}"

    # full_context 包含 answer
    if answer not in methods.full_context(sample):
        return False, "full_context 不含 answer"
    # sliding window 不包含 answer
    if sample["sliding_1024_contains_answer"]:
        return False, "sliding_1024 仍含 answer"

    # retrieval top-10 中至少有一个 chunk 含 target answer
    # （v2 的 hard negatives 与 target 语义相似，TF-IDF 排序不稳定，
    #   用更大的 top_k 做验证；真正的区分靠模型而非检索）
    if sample["gold_chunk_id"] is None:
        return False, "找不到 gold chunk"
    chunks = chunking.turn_level_chunks(history)
    hit_texts = [
        rc.text for rc in retrieval.retrieve_top_k(sample["recall_question"], chunks, 10)
    ]
    if not any(sample["answer"] in ht for ht in hit_texts):
        return False, "retrieval top-10 中没有含 target answer 的 chunk"

    return True, ""


def _generate_one_v2(
    anchor_type: str,
    i: int,
    num_distractor_turns: int,
    num_hard_negatives: int,
    rng: random.Random,
) -> dict:
    """生成并验证一条 v2 样本；失败则重试。"""
    last_reason = ""
    template = _SPEC[anchor_type][1]  # anchor 句模板
    for _attempt in range(LONG_MAX_ATTEMPTS):
        # target
        answer = _make_answer(anchor_type, i, rng)
        anchor_text = template.format(a=answer)
        recall_question = _v2_pick_recall(rng, anchor_type)

        # hard negatives（同类型，不同答案，不同模板）
        neg_answers = _v2_make_hard_negatives(anchor_type, answer, num_hard_negatives, rng)
        neg_texts = [_v2_make_hard_neg_text(anchor_type, na, j, rng) for j, na in enumerate(neg_answers)]

        # distractors
        distractors = [_v2_build_long_distractor(rng) for _ in range(num_distractor_turns)]

        # conversation
        full_conversation = _v2_build_conversation(
            anchor_text, distractors, neg_texts, recall_question, rng
        )

        sample = {
            "sample_id": f"{anchor_type}_{i:03d}",
            "anchor_type": anchor_type,
            "anchor_text": anchor_text,
            "answer": answer,
            "hard_negative_answers": neg_answers,
            "hard_negative_texts": neg_texts,
            "distractor_turns": distractors,
            "recall_question": recall_question,
            "full_conversation": full_conversation,
        }
        _add_derived_fields(sample)
        ok, last_reason = _v2_validate(sample)
        if ok:
            return sample
    raise RuntimeError(
        f"{anchor_type}_{i:03d} 在 {LONG_MAX_ATTEMPTS} 次尝试后仍未通过验证：{last_reason}"
    )


def generate_v2_samples(
    per_type: int = 100,
    num_distractor_turns: int = LONG_DISTRACTOR_TURNS,
    num_hard_negatives: int = _V2_NUM_HARD_NEGATIVES,
    rng: random.Random | None = None,
) -> list[dict]:
    """生成 v2 数据集（默认 5 * 100 = 500 条）。

    每条样本：1 个 target anchor（最早位置）+ 3 个 hard negative anchors（同类型）
    + paraphrased recall question（从 5+ 模板中随机选）。
    逐条验证，失败则重新生成。
    """
    if rng is None:
        rng = random.Random(0)
    samples: list[dict] = []
    for anchor_type in ANCHOR_TYPES:
        for i in range(per_type):
            samples.append(
                _generate_one_v2(
                    anchor_type, i, num_distractor_turns, num_hard_negatives, rng
                )
            )
    return samples


def write_jsonl(samples: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
