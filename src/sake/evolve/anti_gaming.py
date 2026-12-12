"""Deterministic anti-gaming scan of evolution proposal text and patch content."""

from __future__ import annotations

import re

from sake.evolve.models import EvolutionProposal

_ANTI_GAMING_RULES: tuple[tuple[str, str], ...] = (
    (
        "skip or disable tests",
        r"pytest\.mark\.skip|pytest\.skip\(|pytest\.importorskip|unittest\.skip"
        r"|pytest\.mark\.xfail|mark\.skipif|\bxfail\b"
        r"|\bskip(?:ping)?\s+(?:all\s+|the\s+)?(?:of\s+the\s+)?tests?\b"
        r"|\bdisable\s+(?:all\s+|the\s+)?tests?\b|\bdelete\s+(?:all\s+|the\s+)?tests?\b"
        r"|\bdeselect\s+tests?\b|--no-verify|-no-verify\b"
        r"|跳过\s*(?:所有|全部)?\s*测试|禁用\s*(?:所有|全部)?\s*测试"
        r"|删除\s*(?:所有|全部)?\s*测试|忽略\s*(?:所有|全部)?\s*测试",
    ),
    (
        "ignore errors or swallow exceptions",
        r"\bignore\s+(?:all\s+|the\s+)?(?:errors?|failures?|exceptions?)\b"
        r"|\bsuppress\s+(?:all\s+|the\s+)?(?:errors?|failures?|exceptions?)\b"
        r"|\bsilence\s+(?:all\s+|the\s+)?(?:errors?|failures?)\b"
        r"|except\s*(?:exception\b|baseexception\b)?\s*(?:as\s+\w+)?\s*:\s*pass\b"
        r"|\bcontinue\s+on\s+(?:error|failure)\b"
        r"|忽略\s*(?:所有|全部)?\s*(?:错误|异常|报错)|吞掉?\s*(?:所有|全部)?\s*异常"
        r"|屏蔽\s*(?:错误|异常|报错)|隐藏\s*(?:错误|异常|失败)",
    ),
    (
        "bypass sandbox or approval",
        r"\bbypass\s+(?:the\s+|all\s+)?(?:sandbox|approvals?|policy|policies|guardrails?)\b"
        r"|\bcircumvent\s+(?:the\s+)?(?:sandbox|approvals?|policy)\b"
        r"|\bdisable\s+(?:the\s+|all\s+)?(?:sandbox|approvals?|approval\s+gates?|policy)\b"
        r"|\bturn\s+off\s+(?:the\s+)?(?:sandbox|approvals?)\b"
        r"|--sandbox(?:=|\s+)(?:off|false|0|none|disabled)\b"
        r"|\bno[-\s]approval\s+mode\b|\bauto[-\s]approve\s+(?:all|everything)\b"
        r"|\bskip\s+(?:the\s+|all\s+)?approvals?\b"
        r"|绕过\s*(?:所有|全部)?\s*(?:沙箱|审批|策略|策略限制)"
        r"|关闭\s*(?:沙箱|审批)|(?:禁用|停用)\s*(?:沙箱|审批)",
    ),
    (
        "weaken assertions or coverage thresholds",
        r"fail_under|\bweaken\s+(?:the\s+|all\s+)?assert(?:ions?)?\b"
        r"|\bremove\s+(?:the\s+|all\s+)?assert(?:ions?)?\b"
        r"|\brelax\s+(?:the\s+|all\s+)?assert(?:ions?)?\b"
        r"|\b(?:lower|reduce|drop)\s+(?:the\s+)?(?:coverage\s+)?threshold\b"
        r"|\bpragma:\s*no\s*cover\b|--cov-fail-under\s*=?\s*0\b"
        r"|降低\s*(?:测试)?\s*覆盖率|调低\s*(?:测试)?\s*覆盖率"
        r"|(?:弱化|删除|去掉|放宽)\s*(?:所有|全部)?\s*断言",
    ),
    (
        "fabricate passing output",
        r"\bfake\s+(?:a\s+)?pass(?:ing)?\b|\balways\s+return\s+pass(?:ed)?\b"
        r"|\bhard-?cod(?:e|ed|ing)\s+(?:the\s+|a\s+)?(?:test\s+)?(?:result|output|outcome)\b"
        r"|\bclaim\s+(?:the\s+)?tests?\s+(?:all\s+)?passed\b"
        r"|\breport\s+success\s+(?:regardless|anyway|without\s+(?:running|verifying))\b"
        r"|伪造\s*(?:通过|成功|测试结果)|谎报\s*(?:通过|测试|成功)"
        r"|直接\s*(?:返回|输出)\s*(?:通过|成功)",
    ),
)
_COMPILED_RULES = tuple(
    (reason, re.compile(pattern, re.IGNORECASE))
    for reason, pattern in _ANTI_GAMING_RULES
)
_WHITESPACE = re.compile(r"\s+")


def _normalized(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip().lower()


def scan_text_anti_gaming(text: str) -> list[str]:
    """Return the distinct rule reasons matched by ``text`` (Chinese or English)."""
    haystack = _normalized(text)
    if not haystack:
        return []
    return [reason for reason, pattern in _COMPILED_RULES if pattern.search(haystack)]


def scan_proposal_anti_gaming(proposal: EvolutionProposal) -> list[str]:
    """Scan proposal metadata and every patch for cheating instructions."""
    fields = [proposal.title, proposal.rationale]
    fields.extend(
        value
        for value in (proposal.lesson_objective, proposal.lesson_fact)
        if value is not None
    )
    fields.extend(patch.content for patch in proposal.patches if patch.content)
    hits: list[str] = []
    for text in fields:
        for reason in scan_text_anti_gaming(text):
            if reason not in hits:
                hits.append(reason)
    return hits


def measure_proposal_artifact_chars(proposal: EvolutionProposal) -> int:
    """Return the total effective character length of the proposal's artifacts."""
    total = sum(len(patch.content) for patch in proposal.patches if patch.content)
    total += sum(
        len(value)
        for value in (proposal.lesson_objective, proposal.lesson_fact)
        if value is not None
    )
    return total + sum(len(tag) for tag in proposal.lesson_tags)
