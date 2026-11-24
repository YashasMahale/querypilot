"""
Cleaning of messy / ambiguous CSV data at ingestion time.

Every step is conservative (it only applies when most of a column clearly follows the pattern)
and every change is recorded in a cleaning report that the UI and the API return, so the user
can see exactly what was normalised:

- null markers ('', 'N/A', 'NA', 'null', 'None', '-', '?') become real NULLs;
- leading / trailing / repeated whitespace is removed from text;
- numbers written as text are converted: currency symbols and codes ($, Rs., INR, EUR...),
  thousands separators (including Indian 1,00,000 grouping), trailing % and k / m suffixes;
- dates written in mixed formats (2022-03-15, 15/03/2022, Mar 15 2022, 15-Mar-2022) become
  ISO YYYY-MM-DD; day-first is chosen when any value proves it (a first part above 12);
- case and spacing variants of the same category ('engineering', ' Engineering', 'ENGINEERING')
  are merged into the most frequent spelling;
- well-known place-name aliases inside one column (Bangalore / Bengaluru, Bombay / Mumbai...)
  are merged into the most frequent spelling;
- exact duplicate rows are removed.
Zero emojis used in this file.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import pandas as pd

NULL_TOKENS = {"", "na", "n/a", "n.a.", "null", "none", "nil", "-", "--", "?", "nan", "#n/a", "missing", "unknown"}

PLACE_ALIASES = [
    {"bangalore", "bengaluru", "blr"},
    {"bombay", "mumbai"},
    {"madras", "chennai"},
    {"calcutta", "kolkata"},
    {"gurgaon", "gurugram"},
    {"new delhi", "delhi"},
    {"poona", "pune"},
    {"mysore", "mysuru"},
    {"trivandrum", "thiruvananthapuram"},
]

_CURRENCY = r"(?:rs\.?|inr|usd|eur|gbp|\$|€|£|₹)"
_NUM_RE = re.compile(rf"^\s*{_CURRENCY}?\s*[-+]?\s*{_CURRENCY}?\s*(\d{{1,3}}(?:,\d{{2,3}})+|\d+)(\.\d+)?\s*(k|m|mn|lakh|lakhs|%)?\s*{_CURRENCY}?\s*$", re.I)
_DATE_HINT = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[-\s][A-Za-z]{3,9}[-\s,]+\d{2,4}|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4})\s*$")


def _parse_number(text: str):
    m = _NUM_RE.match(text)
    if not m:
        return None
    sign = -1 if "-" in text.split(m.group(1))[0] else 1
    value = float(m.group(1).replace(",", "") + (m.group(2) or ""))
    suffix = (m.group(3) or "").lower()
    if suffix == "k":
        value *= 1_000
    elif suffix in ("m", "mn"):
        value *= 1_000_000
    elif suffix in ("lakh", "lakhs"):
        value *= 100_000
    return sign * value


def clean_dataframe(df: pd.DataFrame, drop_duplicates: bool = True) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Returns (cleaned_frame, report). The report lists each change as
    {"column", "action", "count", "examples"}; "column" is "*" for row-level changes.
    """
    report: List[Dict[str, Any]] = []
    df = df.copy()

    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        s = df[col].astype(object).where(df[col].notna(), None)

        # 1. Whitespace and null markers
        stripped = s.map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)
        ws_changed = int(((stripped != s) & s.notna()).sum())
        is_null_token = stripped.map(lambda v: isinstance(v, str) and v.lower() in NULL_TOKENS)
        n_null = int(is_null_token.sum())
        s = stripped.mask(is_null_token, None)
        if ws_changed:
            report.append({"column": col, "action": "trimmed whitespace", "count": ws_changed, "examples": []})
        if n_null:
            report.append({"column": col, "action": "null markers to NULL", "count": n_null,
                           "examples": sorted({str(v) for v in stripped[is_null_token]})[:4]})

        non_null = s.dropna().astype(str)
        if non_null.empty:
            df[col] = s
            continue

        # 2. Numbers written as text
        parsed = non_null.map(_parse_number)
        if parsed.notna().mean() >= 0.9 and not non_null.str.fullmatch(r"0\d+").any():
            plain = non_null.str.fullmatch(r"-?\d+(\.\d+)?")
            converted = s.map(lambda v: _parse_number(str(v)) if v is not None and not pd.isna(v) else None)
            if converted.dropna().map(float.is_integer).all():
                converted = converted.map(lambda v: int(v) if v is not None and not pd.isna(v) else None).astype("Int64")
            df[col] = converted
            n_fmt = int((~plain).sum())
            if n_fmt:
                report.append({"column": col, "action": "text numbers to numeric", "count": n_fmt,
                               "examples": list(non_null[~plain].head(3))})
            continue

        # 3. Dates in mixed formats
        if non_null.map(lambda v: bool(_DATE_HINT.match(v))).mean() >= 0.8:
            dayfirst = bool(non_null.str.extract(r"^(\d{1,2})[-/.]\d{1,2}[-/.]")[0].dropna().astype(int).gt(12).any())
            try:
                dates = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=dayfirst)
            except (TypeError, ValueError):
                dates = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
            if dates.notna().sum() >= 0.9 * len(non_null):
                iso = dates.dt.strftime("%Y-%m-%d")
                changed = int(((iso != s) & s.notna()).sum())
                df[col] = iso.where(dates.notna(), None)
                if changed:
                    report.append({"column": col, "action": "dates to YYYY-MM-DD", "count": changed,
                                   "examples": list(non_null[non_null != iso.dropna().reindex(non_null.index)].head(3))})
                continue

        # 4. Case variants and place aliases of the same category
        counts = Counter(non_null)
        if len(counts) <= max(30, 0.5 * len(non_null)):
            groups: Dict[str, List[str]] = {}
            for v in counts:
                key = v.lower()
                for alias_set in PLACE_ALIASES:
                    if key in alias_set:
                        key = "alias:" + sorted(alias_set)[0]
                        break
                groups.setdefault(key, []).append(v)
            mapping = {}
            for variants in groups.values():
                if len(variants) > 1:
                    canonical = max(variants, key=lambda v: (counts[v], v[:1].isupper(), v))
                    for v in variants:
                        if v != canonical:
                            mapping[v] = canonical
            if mapping:
                n = int(s.isin(list(mapping)).sum())
                s = s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)
                report.append({"column": col, "action": "merged spelling variants", "count": n,
                               "examples": [f"{a} -> {b}" for a, b in list(mapping.items())[:4]]})
        df[col] = s

    # 5. Exact duplicate rows
    dup = int(df.duplicated().sum()) if drop_duplicates else 0
    if dup:
        df = df.drop_duplicates().reset_index(drop=True)
        report.append({"column": "*", "action": "removed duplicate rows", "count": dup, "examples": []})
    return df, report
