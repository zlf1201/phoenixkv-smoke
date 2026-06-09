"""prompt 拼装。

集中管理各方法的 prompt 文本格式，便于以后统一调整模板。
"""
from __future__ import annotations

QUESTION_HEADER = "[Question]"
RECOVERED_HEADER = "[Recovered Memory]"
RECENT_HEADER = "[Recent Context]"


def render_turns(turns: list[dict]) -> str:
    """把对话轮渲染为多行文本。"""
    return "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns)


def with_question(body: str, question: str) -> str:
    """在正文后追加 [Question] 段。"""
    return f"{body}\n\n{QUESTION_HEADER}\n{question}"


def rehydrate_prompt(
    recovered_chunks: list[str], recent_context: str, question: str
) -> str:
    """phoenix_rehydrate_sim 的三段式 prompt：
    [Recovered Memory] / [Recent Context] / [Question]。
    """
    recovered = "\n".join(recovered_chunks) if recovered_chunks else "(none)"
    return (
        f"{RECOVERED_HEADER}\n{recovered}\n\n"
        f"{RECENT_HEADER}\n{recent_context}\n\n"
        f"{QUESTION_HEADER}\n{question}"
    )


def rehydrate_structured_prompt(
    memory_entries: list[dict], recent_context: str, question: str
) -> str:
    """phoenix_rehydrate_structured 的结构化 prompt。

    memory_entries: [{"turn_id": int, "type": str, "candidates": list[str], "text": str}]
    """
    if not memory_entries:
        recovered = "(no memories retrieved)"
    else:
        lines = []
        for i, mem in enumerate(memory_entries, 1):
            cands = ", ".join(mem.get("candidates", []))
            lines.append(
                f"Memory {i}:\n"
                f"  - turn_id: {mem.get('turn_id', '?')}\n"
                f"  - type: {mem.get('type', 'unknown')}\n"
                f"  - extracted_candidates: {cands or '(none)'}\n"
                f"  - text: {mem.get('text', '')}"
            )
        recovered = "\n".join(lines)

    instruction = (
        "The question asks about the earliest/original user-provided fact. "
        "If multiple similar memories appear, choose the memory with the smallest "
        "turn_id that matches the question. Answer only the extracted value."
    )

    return (
        f"{RECOVERED_HEADER}\n{recovered}\n\n"
        f"Instruction: {instruction}\n\n"
        f"{RECENT_HEADER}\n{recent_context}\n\n"
        f"{QUESTION_HEADER}\n{question}"
    )


def rehydrate_type_adaptive_prompt(
    memory_entries: list[dict], recent_context: str, question: str, anchor_type: str,
    mode: str = "full",
) -> str:
    """phoenix_rehydrate_type_adaptive 的类型自适应 prompt。

    mode:
        "full"            — 输出 turn_id + type + candidates + text（v4 原版）
        "no_candidate"    — 只输出 turn_id + type + text（ablation：不给候选值）
        "candidate_only"  — 只输出 turn_id + type + candidates（ablation：不给原文）

    memory_entries: [{"turn_id": int, "type": str, "candidates": list[str],
                     "text": str, "preference_statement": str, "answer_candidate": str}]
    """
    if not memory_entries:
        recovered = "(no memories retrieved)"
    else:
        lines = []
        for i, mem in enumerate(memory_entries, 1):
            turn_id = mem.get("turn_id", "?")
            mtype = mem.get("type", "unknown")

            if anchor_type == "preference":
                pref_stmt = mem.get("preference_statement", mem.get("text", ""))
                ans_cand = mem.get("answer_candidate", "")
                if mode == "no_candidate":
                    # no candidate: 只给 text
                    lines.append(
                        f"Memory {i}:\n"
                        f"  - turn_id: {turn_id}\n"
                        f"  - type: user_preference\n"
                        f"  - text: {mem.get('text', '')}"
                    )
                elif mode == "candidate_only":
                    # candidate only: 只给 preference_statement + answer_candidate
                    lines.append(
                        f"Memory {i}:\n"
                        f"  - turn_id: {turn_id}\n"
                        f"  - type: user_preference\n"
                        f"  - preference_statement: {pref_stmt}\n"
                        f"  - answer_candidate: {ans_cand or '(not extracted)'}"
                    )
                else:
                    # full
                    lines.append(
                        f"Memory {i}:\n"
                        f"  - turn_id: {turn_id}\n"
                        f"  - type: user_preference\n"
                        f"  - preference_statement: {pref_stmt}\n"
                        f"  - answer_candidate: {ans_cand or '(not extracted)'}\n"
                        f"  - text: {mem.get('text', '')}"
                    )
            else:
                cands = ", ".join(mem.get("candidates", []))
                if mode == "no_candidate":
                    lines.append(
                        f"Memory {i}:\n"
                        f"  - turn_id: {turn_id}\n"
                        f"  - type: {mtype}\n"
                        f"  - text: {mem.get('text', '')}"
                    )
                elif mode == "candidate_only":
                    lines.append(
                        f"Memory {i}:\n"
                        f"  - turn_id: {turn_id}\n"
                        f"  - type: {mtype}\n"
                        f"  - extracted_candidates: {cands or '(none)'}"
                    )
                else:
                    lines.append(
                        f"Memory {i}:\n"
                        f"  - turn_id: {turn_id}\n"
                        f"  - type: {mtype}\n"
                        f"  - extracted_candidates: {cands or '(none)'}\n"
                        f"  - text: {mem.get('text', '')}"
                    )
        recovered = "\n".join(lines)

    # type-specific instruction
    if anchor_type == "preference":
        instruction = (
            "The question asks about the user's earlier preference or constraint. "
            "Answer with the specific preference value or restriction only."
        )
    else:
        instruction = (
            "The question asks about the earliest/original user-provided fact. "
            "If multiple similar memories appear, choose the memory with the smallest "
            "turn_id that matches the question. Answer only the extracted value."
        )

    return (
        f"{RECOVERED_HEADER}\n{recovered}\n\n"
        f"Instruction: {instruction}\n\n"
        f"{RECENT_HEADER}\n{recent_context}\n\n"
        f"{QUESTION_HEADER}\n{question}"
    )
