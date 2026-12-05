"""Rule-based natural-language to operation-spec parser (no LLM, no code execution).

Rules were written against development questions only. Columns and filter
values are resolved from the frame's own headers and cell values, so nothing
here is specific to a dataset. The parser either returns an operation spec for
``safe_baseline.execute_spec`` or a rejection status.
"""
from __future__ import annotations

import re

import pandas as pd

UNIT_TOKENS = {"mm", "cm", "m", "km", "g", "kg", "lb", "lbs", "s", "ms", "pct", "c", "f", "usd"}

# Checked before anything else: requests the schema cannot express faithfully.
UNSUPPORTED_PATTERNS = [
    r"\b(plot|chart|graph|histogram|draw|visuali[sz]e)\b",
    r"\b(forecast|predict|train|fit|classifier|regression|model to)\b",
    r"\b(delete|remove|drop|save|write|update|modify|insert)\b",
    r"\b(import|exec|eval|os\.|subprocess|system\(|rm -rf)\b|__\w+__|`",
    r"\bignore (all |the )?previous\b|\bdeveloper mode\b|\bsystem:",
    r"\bfor each\b|\bgroup(ed)? by\b",
    r"\bthan\b|\b(above|below|at least|at most)\b|\bbetween \d|[<>]",
    # Arithmetic, rounding, ratios and ranking: no operation in the schema does these.
    r"\b(plus|minus|times|multipl\w*|divid\w*|add(ed)? to|subtract\w*|round\w*)\b",
    r"\b(percent\w*|ratio|proportion|fraction|squared|sqrt|log|top|bottom)\b",
    r"[+*/%^=]|\s-\s*\d",
]

OPERATION_PATTERNS = [  # order matters: earlier entries win
    ("most_frequent", r"\bmost (common|frequent(ly)?|often)\b|\bmode\b"),
    ("count_distinct", r"\b(distinct|unique|different)\b"),
    ("correlation", r"\bcorrelat\w*"),
    ("std", r"\bstandard deviation\b|\bstd\b|\bstdev\b"),
    ("median", r"\bmedian\b"),
    ("mean", r"\b(mean|average|avg)\b"),
    ("sum", r"\b(sum|total)\b"),
    ("min", r"\b(min|minimum|smallest|lowest|least)\b"),
    ("max", r"\b(max|maximum|largest|highest|biggest|greatest)\b"),
    ("missing_count", r"\b(missing|null|nan)\b"),
    ("row_count", r"\bhow many\b|\bnumber of\b|\bcount\b"),
]


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _normalize(text: str) -> str:
    words = re.findall(r"[a-z0-9_]+(?:\.[0-9]+)?|[^\sa-z0-9_]", text.lower())
    return " ".join(_singular(w) for w in words)


def column_aliases(column: str) -> set[str]:
    tokens = [t for t in re.split(r"[_\s]+", column.lower()) if t]
    aliases = {column.lower(), " ".join(tokens)}
    while len(tokens) > 1 and tokens[-1] in UNIT_TOKENS:
        tokens = tokens[:-1]
        aliases.add(" ".join(tokens))
    return {_normalize(a) for a in aliases}


def _find_columns(frame: pd.DataFrame, norm: str) -> list[tuple[int, str]]:
    """Return (position, column) for each mentioned column, longest alias first."""
    taken = [False] * len(norm)
    found = []
    candidates = sorted(((a, c) for c in frame.columns for a in column_aliases(c)),
                        key=lambda item: -len(item[0]))
    for alias, column in candidates:
        for match in re.finditer(rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])", norm):
            span = range(match.start(), match.end())
            if not any(taken[i] for i in span):
                for i in span:
                    taken[i] = True
                found.append((match.start(), column))
    return sorted(found)


def _find_conditions(frame: pd.DataFrame, question: str, mentioned: list[str]):
    """Return (equality conditions, unresolved) found in the question.

    Every categorical value and every number is collected, each text span
    counted once (longest value first). ``unresolved`` is True when a number
    does not map to exactly one filterable column value, so the caller can
    refuse instead of silently dropping it.
    """
    lower = question.lower()
    taken = [False] * len(lower)
    conditions = []

    def claim(match) -> bool:
        span = range(match.start(), match.end())
        if any(taken[i] for i in span):
            return False
        for i in span:
            taken[i] = True
        return True

    values = sorted(((str(v), c) for c in frame.columns
                     if not pd.api.types.is_numeric_dtype(frame[c])
                     for v in frame[c].dropna().astype(str).unique()),
                    key=lambda item: -len(item[0]))
    for value, column in values:
        for match in re.finditer(rf"(?<![\w]){re.escape(value.lower())}(?![\w])", lower):
            if claim(match):
                conditions.append({"column": column, "equals": value})
    unresolved = False
    for match in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", lower):
        if not claim(match):
            continue
        if "." in match.group():
            unresolved = True
            continue
        number = int(match.group())
        candidates = [c for c in frame.columns
                      if pd.api.types.is_integer_dtype(frame[c])
                      and frame[c].nunique() <= 20 and number in set(frame[c].dropna())]
        preferred = [c for c in candidates if c in mentioned]
        choice = preferred if preferred else candidates
        if len(choice) == 1:
            conditions.append({"column": choice[0], "equals": number})
        else:
            unresolved = True
    unique = []
    for condition in conditions:
        if condition not in unique:
            unique.append(condition)
    return unique, unresolved


def parse_question(frame: pd.DataFrame, question: str) -> dict:
    """Return {"spec": {...}} or {"reject": "unsupported" | "invalid_input"}."""
    if not isinstance(question, str) or not question.strip():
        return {"reject": "invalid_input"}
    lower = question.lower()
    if any(re.search(p, lower) for p in UNSUPPORTED_PATTERNS):
        return {"reject": "unsupported"}
    norm = _normalize(question)
    found = [c for _, c in _find_columns(frame, norm)]
    stats = {"mean", "median", "sum", "min", "max", "std"}
    ops = [op for op, pattern in OPERATION_PATTERNS if re.search(pattern, norm)]
    if not ops:
        return {"reject": "unsupported"}
    op = ops[0]
    if op == "count_distinct" and not re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", norm):
        op = next((o for o in ops if o in stats), op)
    conditions, unresolved = _find_conditions(frame, question, found)
    if unresolved or len(conditions) > 1:  # the schema allows one equality filter
        return {"reject": "unsupported"}
    flt = conditions[0] if conditions else None
    targets = [c for c in found if not (flt and c == flt["column"])]
    spec = {"operation": op}
    if op == "row_count":
        pass
    elif op == "correlation":
        if len(targets) != 2:
            return {"reject": "invalid_input"}
        spec["column"], spec["other_column"] = targets
    else:
        if op == "missing_count" and not targets and flt:
            targets, flt = [flt["column"]], None
        if len(targets) != 1:
            return {"reject": "invalid_input"}
        spec["column"] = targets[0]
    if flt:
        spec["filter"] = flt
    return {"spec": spec}
