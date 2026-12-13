"""Grammar, spelling, punctuation, and style error detection (Phase 8.1).

Uses language_tool_python ('en-GB') when a Java JRE is available and reachable,
and falls back cleanly to UK-whitelisted pyspellchecker for spelling (reporting
grammar detection as unavailable) when Java/LanguageTool cannot run.
"""

from __future__ import annotations

import html
import os
import re
import shutil
from pathlib import Path
from typing import Any

from model import WORD_RE, _get_spellchecker, _is_known_with_uk_rules

# Default portable Temurin JRE location on Windows if java isn't already on PATH
_USER_JRE_ROOT = Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\temurin-21-jre"))

_NOISY_RULE_IDS = {
    "WHITESPACE_RULE",
    "SENTENCE_WHITESPACE",
    "COMMA_PARENTHESIS_WHITESPACE",
    "DOUBLE_PUNCTUATION",
    "CURRENCY",
    "EN_QUOTES",
    "MORFOLOGIK_RULE_EN_US",
}

_NOISY_STYLE_PREFIXES = (
    "WORDINESS",
    "REDUNDANCY",
    "PASSIVE_VOICE",
    "OXFORD_SPELLING",
)

_MAX_PER_RULE = 3
_MAX_TOTAL_ISSUES = 25


def _ensure_java_on_path() -> bool:
    """Locate java executable on PATH, JAVA_HOME, or known user-local Temurin path."""
    if shutil.which("java"):
        return True
    java_home = os.getenv("JAVA_HOME", "").strip()
    if java_home:
        candidate = Path(java_home) / "bin" / ("java.exe" if os.name == "nt" else "java")
        if candidate.exists():
            os.environ["PATH"] = str(candidate.parent) + os.pathsep + os.environ.get("PATH", "")
            return True
    if _USER_JRE_ROOT.exists():
        for exe in _USER_JRE_ROOT.rglob("java.exe" if os.name == "nt" else "java"):
            os.environ["JAVA_HOME"] = str(exe.parent.parent)
            os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ.get("PATH", "")
            return True
    return False


_LT_SINGLETON: Any = None
_LT_INIT_ATTEMPTED = False


GRAMMAR_UNAVAILABLE_NOTICE = "Grammar checking unavailable (spelling only)"


def get_language_tool(force_retry: bool = False):
    """Lazily initialize singleton LanguageTool('en-GB') server if Java & loopback HTTP work."""
    global _LT_SINGLETON, _LT_INIT_ATTEMPTED
    if os.getenv("DISABLE_LANGUAGETOOL", "").strip().lower() in ("1", "true", "yes"):
        return None
    if _LT_SINGLETON is not None and not force_retry:
        return _LT_SINGLETON
    if _LT_INIT_ATTEMPTED and not force_retry:
        return None
    _LT_INIT_ATTEMPTED = True
    if not _ensure_java_on_path():
        return None
    try:
        from concurrent.futures import ThreadPoolExecutor
        import language_tool_python

        def _init_lt():
            return language_tool_python.LanguageTool("en-GB")

        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_init_lt)
            _LT_SINGLETON = fut.result(timeout=15.0)
        return _LT_SINGLETON
    except Exception:
        _LT_SINGLETON = None
        return None


def split_sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Split raw essay into exact (start, end, sentence_text) spans preserving original offsets."""
    if not text:
        return []
    spans: list[tuple[int, int, str]] = []
    start = 0
    for m in re.finditer(r"[.!?]+(?:\s+|\n+|$)", text):
        end = m.end()
        seg = text[start:end]
        # Trim trailing whitespace from span end while keeping exact indices
        trimmed_end = end - (len(seg) - len(seg.rstrip()))
        trimmed_start = start + (len(seg) - len(seg.lstrip()))
        if trimmed_end > trimmed_start:
            spans.append((trimmed_start, trimmed_end, text[trimmed_start:trimmed_end]))
        start = end
    if start < len(text):
        tail = text[start:]
        ts = start + (len(tail) - len(tail.lstrip()))
        te = len(text) - (len(tail) - len(tail.rstrip()))
        if te > ts:
            spans.append((ts, te, text[ts:te]))
    if not spans and text.strip():
        s0 = len(text) - len(text.lstrip())
        e0 = len(text.rstrip())
        spans.append((s0, e0, text[s0:e0]))
    return spans


def _find_sentence_index(char_start: int, sent_spans: list[tuple[int, int, str]]) -> int:
    for idx, (s, e, _) in enumerate(sent_spans):
        if s <= char_start < e:
            return idx
    for idx, (s, e, _) in enumerate(sent_spans):
        if char_start <= e:
            return idx
    return max(0, len(sent_spans) - 1)


def _map_lt_category(raw_cat: str, rule_id: str) -> str:
    cat = (raw_cat or "").upper()
    rid = (rule_id or "").upper()
    if "TYPO" in cat or "MISSPELLING" in cat or "MORFOLOGIK" in rid or "HUNSPELL" in rid or "SPELLING" in cat:
        return "spelling"
    if "PUNCTUATION" in cat or "COMMA" in rid or "APOSTROPHE" in rid:
        return "punctuation"
    if "STYLE" in cat or "REDUNDANCY" in cat or "COLLOCATIONS" in cat or "CONFUSED_WORDS" in cat:
        return "style"
    return "grammar"


def _is_noisy_match(
    rule_id: str,
    error_text: str,
    category: str,
    prompt_words: set[str],
    spell: Any,
) -> bool:
    rid = (rule_id or "").upper()
    if rid in _NOISY_RULE_IDS or any(rid.startswith(p) for p in _NOISY_STYLE_PREFIXES):
        return True
    tok = (error_text or "").strip()
    if not tok:
        return True
    # Acronym / all-caps short token casing noise
    if tok.isupper() and len(tok) <= 6 and category in ("spelling", "style", "grammar"):
        return True
    if rid == "UPPERCASE_SENTENCE_START" and len(tok) <= 2:
        return True
    if category == "spelling":
        low = tok.lower()
        if low in prompt_words:
            return True
        if spell is not None and re.fullmatch(r"[A-Za-z]+", tok) and _is_known_with_uk_rules(low, spell):
            return True
    return False


def _detect_fallback_pyspellchecker(
    essay: str,
    prompt: str,
    sent_spans: list[tuple[int, int, str]],
) -> dict[str, Any]:
    """UK-whitelisted pyspellchecker fallback when Java/LanguageTool is unavailable."""
    spell = _get_spellchecker()
    prompt_words = {w.lower() for w in WORD_RE.findall(prompt or "") if w.isalpha()}
    raw_alpha = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\b[A-Za-z]{3,}\b", essay)]
    alpha_lows = [tok.lower() for _, _, tok in raw_alpha]
    unknown = spell.unknown(alpha_lows) if alpha_lows else set()

    issues: list[dict[str, Any]] = []
    seen_words: dict[str, int] = {}
    for start, end, tok in raw_alpha:
        low = tok.lower()
        if tok.isupper() and len(tok) <= 6:
            continue
        if low not in unknown or low in prompt_words or _is_known_with_uk_rules(low, spell):
            continue
        seen_words[low] = seen_words.get(low, 0) + 1
        if seen_words[low] > _MAX_PER_RULE:
            continue
        sugg = spell.correction(low)
        issues.append(
            {
                "sentence_index": _find_sentence_index(start, sent_spans),
                "char_start": int(start),
                "char_end": int(end),
                "error_text": essay[start:end],
                "category": "spelling",
                "suggested_fix": str(sugg) if sugg and sugg != low else "",
                "rule_id": "PYSPELLCHECKER_UK",
                "message": f"Possible spelling error: '{tok}'.",
            }
        )
        if len(issues) >= _MAX_TOTAL_ISSUES:
            break

    return _package_report(
        essay=essay,
        issues=issues,
        detector="pyspellchecker_uk_fallback",
        grammar_available=False,
    )


def _package_report(
    essay: str,
    issues: list[dict[str, Any]],
    detector: str,
    grammar_available: bool,
) -> dict[str, Any]:
    words = WORD_RE.findall(essay or "")
    wc = max(len(words), 1)
    cats = {"spelling": 0, "grammar": 0, "punctuation": 0, "style": 0}
    for it in issues:
        c = it.get("category", "grammar")
        if c in cats:
            cats[c] += 1
    total = len(issues)
    rates = {k: round(v / wc * 100.0, 2) for k, v in cats.items()}
    return {
        "detector": detector,
        "grammar_available": grammar_available,
        "grammar_notice": None if grammar_available else GRAMMAR_UNAVAILABLE_NOTICE,
        "word_count": len(words),
        "total_issues": total,
        "issues_per_100_words": round(total / wc * 100.0, 2),
        "counts_by_category": cats,
        "rates_per_100_words": rates,
        "issues": issues,
    }


def detect_errors(
    essay: str,
    prompt: str = "",
    use_language_tool: bool = True,
) -> dict[str, Any]:
    """Detect spelling, grammar, punctuation, and style issues with verified char offsets."""
    essay_str = str(essay or "")
    sent_spans = split_sentence_spans(essay_str)
    if not essay_str.strip():
        return _package_report("", [], "none", False)

    tool = get_language_tool() if use_language_tool else None
    if tool is None:
        return _detect_fallback_pyspellchecker(essay_str, prompt, sent_spans)

    spell = _get_spellchecker()
    prompt_words = {w.lower() for w in WORD_RE.findall(prompt or "") if w.isalpha()}
    try:
        matches = tool.check(essay_str)
    except Exception:
        return _detect_fallback_pyspellchecker(essay_str, prompt, sent_spans)

    issues: list[dict[str, Any]] = []
    rule_counts: dict[str, int] = {}
    for m in matches:
        start = int(getattr(m, "offset", 0))
        length = int(getattr(m, "error_length", 0))
        end = start + length
        if start < 0 or end <= start or end > len(essay_str):
            continue
        err_txt = essay_str[start:end]
        rid = str(getattr(m, "rule_id", "UNKNOWN"))
        raw_cat = str(getattr(m, "category", ""))
        cat = _map_lt_category(raw_cat, rid)
        if _is_noisy_match(rid, err_txt, cat, prompt_words, spell):
            continue
        rule_counts[rid] = rule_counts.get(rid, 0) + 1
        if rule_counts[rid] > _MAX_PER_RULE:
            continue
        repls = list(getattr(m, "replacements", []) or [])
        sugg = str(repls[0]) if repls else ""
        issues.append(
            {
                "sentence_index": _find_sentence_index(start, sent_spans),
                "char_start": start,
                "char_end": end,
                "error_text": err_txt,
                "category": cat,
                "suggested_fix": sugg,
                "rule_id": rid,
                "message": str(getattr(m, "message", "")).strip(),
            }
        )

    prio = {"grammar": 0, "spelling": 1, "punctuation": 2, "style": 3}
    issues.sort(key=lambda x: (prio.get(x["category"], 9), x["char_start"]))
    issues = issues[:_MAX_TOTAL_ISSUES]
    issues.sort(key=lambda x: x["char_start"])
    return _package_report(
        essay=essay_str,
        issues=issues,
        detector="language_tool_en_gb",
        grammar_available=True,
    )


_CAT_COLORS = {
    "grammar": ("#fee2e2", "#991b1b"),
    "spelling": ("#fef3c7", "#92400e"),
    "punctuation": ("#e0f2fe", "#075985"),
    "style": ("#f3e8ff", "#6b21a8"),
}


def render_highlighted_essay_html(essay: str, issues: list[dict[str, Any]]) -> str:
    """Render HTML-escaped essay text with non-overlapping color-coded issue spans."""
    text = str(essay or "")
    valid = sorted(
        [
            it for it in issues
            if 0 <= int(it["char_start"]) < int(it["char_end"]) <= len(text)
            and text[int(it["char_start"]) : int(it["char_end"])] == it["error_text"]
        ],
        key=lambda x: (int(x["char_start"]), int(x["char_end"])),
    )
    parts: list[str] = [
        "<div style='line-height:1.75; font-size:0.97rem; padding:12px; border:1px solid #e5e7eb; "
        "border-radius:8px; background:#ffffff; color:#111827;'>"
    ]
    cursor = 0
    for it in valid:
        s, e = int(it["char_start"]), int(it["char_end"])
        if s < cursor:
            continue  # Skip overlapping secondary highlight
        if s > cursor:
            parts.append(html.escape(text[cursor:s]).replace("\n", "<br>"))
        bg, fg = _CAT_COLORS.get(str(it.get("category", "grammar")), ("#fee2e2", "#991b1b"))
        sugg = str(it.get("suggested_fix") or "").strip()
        tip = f"[{it.get('category', '')}] {it.get('message', '')}"
        if sugg:
            tip += f" -> Suggestion: {sugg}"
        parts.append(
            f"<mark title=\"{html.escape(tip, quote=True)}\" "
            f"style='background:{bg}; color:{fg}; padding:1px 4px; border-radius:4px; "
            f"border-bottom:2px solid {fg}; font-weight:500;'>"
            f"{html.escape(text[s:e])}</mark>"
        )
        cursor = e
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]).replace("\n", "<br>"))
    parts.append("</div>")
    return "".join(parts)
