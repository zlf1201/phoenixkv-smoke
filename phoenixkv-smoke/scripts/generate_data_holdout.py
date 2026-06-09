#!/usr/bin/env python3
"""生成 held-out hard-negative delayed-reference 数据。

与 smoke_500_v2 使用完全不同的模板、问法、素材，用于检验 v4 是否过拟合模板。

输出：data/processed/smoke_500_holdout.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phoenixkv_smoke.config_io import set_seed

# =============================================================================
# held-out 素材（与 smoke_500_v2 完全不重叠）
# =============================================================================

ANCHOR_TYPES = ["number", "date", "entity", "code_symbol", "preference"]

# --- number: invoice total, device ID, room number, ticket number, storage quota ---
_NUMBER_TEMPLATES = [
    ("invoice total", "Just a heads-up, the invoice total came to {a} dollars."),
    ("device ID", "Quick note — the device ID is {a}."),
    ("room number", "By the way, the lab room number is {a}."),
    ("ticket number", "For the record, my support ticket number is {a}."),
    ("storage quota", "Also, the storage quota allocated is {a} gigabytes."),
]
_NUMBER_ASK = [
    "What was the invoice total amount I mentioned?",
    "Do you recall the device ID I brought up?",
    "Which room number did I reference earlier?",
    "What ticket number did I give you at the start?",
    "How much storage quota did I say was allocated?",
    "Can you remind me of the numerical ID I mentioned first?",
    "The number I stated near the beginning — what was it?",
    "What was the specific figure I referenced initially?",
]

# --- date: renewal date, appointment date, release date, audit date, handover date ---
_DATE_TEMPLATES = [
    ("renewal date", "I should mention — the renewal date falls on {a}."),
    ("appointment date", "Just so you know, the appointment is scheduled for {a}."),
    ("release date", "For your information, the product release date is {a}."),
    ("audit date", "Worth noting, the audit is set for {a}."),
    ("handover date", "A quick heads-up — the handover date is {a}."),
]
_DATE_ASK = [
    "What was the renewal date I mentioned?",
    "When did I say the appointment was scheduled?",
    "What release date did I reference at the beginning?",
    "Can you recall the audit date I provided?",
    "The handover date I gave you — what was it?",
    "Which date did I mention first in our conversation?",
    "What was the specific date I stated early on?",
    "Do you remember the date I brought up initially?",
]

# --- entity: vendor, university, hospital, lab, publisher ---
_ENTITY_TEMPLATES = [
    ("vendor", "For context, the vendor we contracted is called {a}."),
    ("university", "I should note — my alma mater is {a}."),
    ("hospital", "By the way, the hospital I go to is {a}."),
    ("lab", "Quick detail — the research lab I collaborate with is {a}."),
    ("publisher", "Also, the publisher handling our report is {a}."),
]
_ENTITY_POOL = [
    "Silverline Systems", "Oakmont University", "Greystone Hospital",
    "Pinewood Research Lab", "Harborview Press", "Summit Analytics",
    "Redfield University", "Northgate Medical", "Clearwater Labs",
    "Ironclad Publishers", "Bridgewell Corp", "Lakewood Institute",
    "Eastview Hospital", "Cedarpoint Labs", "Pacific Ridge Press",
]
_ENTITY_ASK = [
    "What was the name of the vendor I mentioned?",
    "Which university did I say I attended?",
    "What hospital did I reference earlier?",
    "Can you recall the lab name I brought up first?",
    "The publisher I mentioned — what was it called?",
    "What was the organization name I gave at the start?",
    "Which institution did I mention initially?",
    "Do you remember the company name I stated near the beginning?",
]

# --- code_symbol: snake_case, camelCase, ClassName, config.key, --cli-flag ---
_CODE_TEMPLATES = [
    ("snake_case function", "In our codebase, the key function is named {a}."),
    ("camelCase method", "Quick note — the method we rely on is {a}."),
    ("ClassName", "The core class in that module is {a}."),
    ("config.key", "Important — the config key to watch is {a}."),
    ("--cli-flag", "Also, the CLI flag for this feature is {a}."),
]
_CODE_POOL = [
    "validate_user_input", "parseConfigFile", "DataSyncEngine",
    "app.settings.timeout", "--enable-verbose-logging",
    "merge_sorted_arrays", "serializeToJSON", "ConnectionPool",
    "db.replica.host", "--force-schema-migration",
    "compute_hash_chain", "initializeGateway", "CacheInvalidator",
    "auth.token.secret", "--skip-integrity-check",
]
_CODE_ASK = [
    "What was the function name I mentioned at the start?",
    "Which method did I reference first?",
    "What class name did I bring up earlier?",
    "Can you recall the config key I mentioned?",
    "What CLI flag did I give you initially?",
    "The code identifier I stated near the beginning — what was it?",
    "Which symbol did I mention first in our conversation?",
    "Do you remember the code name I provided at the outset?",
]

# --- preference: allergy, disliked ingredient, preferred format, default editor, preferred language ---
_PREF_TEMPLATES = [
    ("allergy", "A small detail — I'm allergic to {a}."),
    ("disliked ingredient", "I should mention — I really dislike {a} in my food."),
    ("preferred format", "For your reference, I prefer my documents in {a} format."),
    ("default editor", "By the way, my default code editor is {a}."),
    ("preferred language", "Also, I prefer to communicate in {a}."),
]
_PREF_POOL = [
    "shellfish", "mushrooms", "PDF", "Neovim", "Japanese",
    "peanuts", "olives", "Markdown", "Sublime Text", "Korean",
    "gluten", "cilantro", "LaTeX", "IntelliJ IDEA", "Mandarin",
    "dairy", "anchovies", "plain text", "Emacs", "Portuguese",
]
_PREF_ASK = [
    "What allergy did I mention at the beginning?",
    "Which ingredient did I say I dislike?",
    "What document format did I prefer?",
    "Can you recall the editor I said I use by default?",
    "What language did I say I prefer to communicate in?",
    "The dietary restriction I stated early on — what was it?",
    "Which tool did I mention as my personal preference?",
    "Do you remember the preference I shared at the start?",
]

# --- hard negative templates (different wording from target) ---
_HARD_NEG_TEMPLATES = {
    "number": [
        "On a related note, there was another figure — {a}.",
        "Separately, I also tracked a value of {a}.",
        "I also came across the number {a} in a different context.",
    ],
    "date": [
        "There's also a different date to keep in mind — {a}.",
        "A separate timeline involves the date {a}.",
        "In another context, the date {a} came up.",
    ],
    "entity": [
        "I also dealt with a different organization called {a}.",
        "On a separate matter, I worked with {a}.",
        "Another entity I encountered was {a}.",
    ],
    "code_symbol": [
        "There's also a different function called {a} in another module.",
        "A separate utility named {a} handles related work.",
        "In a different part of the codebase, {a} is used.",
    ],
    "preference": [
        "On alternate days, I go for {a} instead.",
        "Sometimes I switch to {a}.",
        "My backup choice is usually {a}.",
    ],
}


def _make_answer(anchor_type: str, idx: int, rng: random.Random) -> str:
    if anchor_type == "number":
        return str(rng.randint(1000, 9999))
    if anchor_type == "date":
        year = rng.randint(2024, 2028)
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        return f"{year:04d}-{month:02d}-{day:02d}"
    if anchor_type == "entity":
        return _ENTITY_POOL[idx % len(_ENTITY_POOL)]
    if anchor_type == "code_symbol":
        return _CODE_POOL[idx % len(_CODE_POOL)]
    if anchor_type == "preference":
        return _PREF_POOL[idx % len(_PREF_POOL)]
    raise ValueError(f"unknown type: {anchor_type}")


def _make_hard_neg(anchor_type: str, target_answer: str, rng: random.Random) -> str:
    pools = {
        "number": lambda: str(rng.randint(1000, 9999)),
        "date": lambda: f"{rng.randint(2024,2028):04d}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
        "entity": lambda: rng.choice(_ENTITY_POOL),
        "code_symbol": lambda: rng.choice(_CODE_POOL),
        "preference": lambda: rng.choice(_PREF_POOL),
    }
    negs = set()
    attempts = 0
    while len(negs) < 3 and attempts < 100:
        cand = pools[anchor_type]()
        if cand != target_answer:
            negs.add(cand)
        attempts += 1
    return list(negs)[:3]


# distractor word pool (no overlap with recall/answer tokens)
_DISTRACTOR_POOL = (
    "meadow glacier harbor lantern compass orchard pebble thunder breeze "
    "canyon willow marble cobble ferry maple cedar quartz ripple drift "
    "amber copper bronze velvet linen cotton woven basket kettle saucer "
    "heron sparrow finch robin magpie swallow kestrel falconry plumage "
    "spruce birch poplar aspen sequoia juniper bramble thicket clearing"
).split()


def _make_distractor(rng: random.Random) -> str:
    n = rng.randint(70, 100)
    words = [rng.choice(_DISTRACTOR_POOL) for _ in range(n)]
    words[0] = words[0].capitalize()
    return " ".join(words) + "."


def _build_conversation(anchor_text, distractors, hard_neg_texts, recall_question, rng):
    n_d = len(distractors)
    positions = sorted(set(rng.sample(range(1, n_d), min(len(hard_neg_texts), n_d))) if n_d > 1 else [])
    if len(positions) < len(hard_neg_texts):
        positions = list(range(1, min(len(hard_neg_texts) + 1, n_d + 1)))

    conv = [{"role": "user", "content": anchor_text}]
    conv.append({"role": "assistant", "content": "Understood, I will remember that."})
    neg_idx = 0
    for i in range(n_d):
        conv.append({"role": "user", "content": distractors[i]})
        conv.append({"role": "assistant", "content": "Noted, thanks for sharing."})
        if neg_idx < len(hard_neg_texts) and i in positions:
            conv.append({"role": "user", "content": hard_neg_texts[neg_idx]})
            conv.append({"role": "assistant", "content": "Got it, noted."})
            neg_idx += 1
    conv.append({"role": "user", "content": recall_question})
    return conv


def normalize_answer(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def generate_holdout_samples(per_type=100, num_distractor_turns=24, rng=None):
    if rng is None:
        rng = random.Random(0)

    templates_map = {
        "number": (_NUMBER_TEMPLATES, _NUMBER_ASK),
        "date": (_DATE_TEMPLATES, _DATE_ASK),
        "entity": (_ENTITY_TEMPLATES, _ENTITY_ASK),
        "code_symbol": (_CODE_TEMPLATES, _CODE_ASK),
        "preference": (_PREF_TEMPLATES, _PREF_ASK),
    }

    samples = []
    for anchor_type in ANCHOR_TYPES:
        templates, ask_pool = templates_map[anchor_type]
        for i in range(per_type):
            # pick template and ask (round-robin with offset for variety)
            tmpl = templates[i % len(templates)]
            ask = ask_pool[i % len(ask_pool)]
            topic, template = tmpl

            answer = _make_answer(anchor_type, i, rng)
            anchor_text = template.format(a=answer)

            neg_answers = _make_hard_neg(anchor_type, answer, rng)
            neg_tmpls = _HARD_NEG_TEMPLATES[anchor_type]
            neg_texts = [neg_tmpls[j % len(neg_tmpls)].format(a=na) for j, na in enumerate(neg_answers)]

            distractors = [_make_distractor(rng) for _ in range(num_distractor_turns)]
            full_conversation = _build_conversation(anchor_text, distractors, neg_texts, ask, rng)

            # derived fields
            history = full_conversation[:-1]
            anchor_turn_id = next(
                (idx for idx, t in enumerate(full_conversation) if t.get("content") == anchor_text), None
            )
            import phoenixkv_smoke.tokenization as tok_mod
            full_text = "\n".join(f"{t['role']}: {t['content']}" for t in full_conversation)
            full_tokens_approx = len(full_text.split())

            samples.append({
                "sample_id": f"{anchor_type}_{i:03d}",
                "anchor_type": anchor_type,
                "anchor_text": anchor_text,
                "answer": answer,
                "hard_negative_answers": neg_answers,
                "hard_negative_texts": neg_texts,
                "distractor_turns": distractors,
                "recall_question": ask,
                "full_conversation": full_conversation,
                "anchor_turn_id": anchor_turn_id,
                "answer_normalized": normalize_answer(answer),
                "full_tokens_approx": full_tokens_approx,
                "sliding_1024_contains_answer": 0,  # will be validated
                "sliding_512_contains_answer": 0,
            })

    return samples


def main():
    parser = argparse.ArgumentParser(description="生成 held-out 数据")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-type", type=int, default=100)
    parser.add_argument("--distractor-turns", type=int, default=24)
    parser.add_argument("--output", default=str(ROOT / "data" / "processed" / "smoke_500_holdout.jsonl"))
    args = parser.parse_args()

    rng = set_seed(args.seed)
    samples = generate_holdout_samples(per_type=args.per_type, num_distractor_turns=args.distractor_turns, rng=rng)

    # Verify: answer only in anchor_text, not in distractors or recall
    for s in samples:
        ans_norm = normalize_answer(s["answer"])
        joined_d = " ".join(s["distractor_turns"])
        assert ans_norm not in normalize_answer(joined_d), f"{s['sample_id']}: answer in distractors"
        assert ans_norm not in normalize_answer(s["recall_question"]), f"{s['sample_id']}: answer in recall"
        assert s["answer"] in s["anchor_text"], f"{s['sample_id']}: answer not in anchor_text"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    counts = {}
    for s in samples:
        counts[s["anchor_type"]] = counts.get(s["anchor_type"], 0) + 1
    toks = [s["full_tokens_approx"] for s in samples]
    print(f"[holdout] wrote {len(samples)} samples -> {args.output}")
    print(f"[holdout] per anchor_type: {counts}")
    print(f"[holdout] full_tokens_approx: min={min(toks)} max={max(toks)} avg={sum(toks)/len(toks):.0f}")


if __name__ == "__main__":
    main()
