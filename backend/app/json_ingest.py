"""
JSON and JSON Lines ingestion: turns (possibly large, nested) JSON documents into relational tables.

Accepted shapes (a single file may mix several of them):
- a list of objects                                   [{...}, {...}]
- an object holding several collections               {"employees": [...], "departments": [...], "settings": {...}}
- a list mixing different kinds of records            [{"type": "payment", ...}, {"type": "login", ...}]
  (split into one table per kind when their fields differ)
- an object keyed by id                               {"u1": {...}, "u2": {...}}
- a single object                                     {...}            (one row)
- JSON Lines / NDJSON                                 one object per line

Mapping rules:
- nested objects are flattened into columns joined by "_"   (customer.address.city -> customer_address_city)
- lists of plain values become one text value                ["a", "b"] -> "a, b"
- lists of objects become a child table <parent>_<field> with a foreign-key column that points at
  the parent row (the parent's own unique id column, or a generated record_id), so questions can
  join them; nesting deeper than MAX_DEPTH levels is kept as JSON text
Zero emojis used in this file.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

MAX_DEPTH = 3


class TableSpec:
    def __init__(self, name: str, frame: pd.DataFrame, primary_key: Optional[str],
                 foreign_keys: List[Dict[str, str]]):
        self.name = name
        self.frame = frame
        self.primary_key = primary_key
        self.foreign_keys = foreign_keys


def load_json_records(path: Path) -> Tuple[Any, str]:
    """
    Returns (document, format). Plain JSON is tried first; if that fails the file is read as
    JSON Lines. Raises ValueError when it is neither.
    """
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    try:
        return json.loads(text), "json"
    except json.JSONDecodeError:
        pass
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"not valid JSON or JSON Lines (line {n}: {e.msg})")
    if not rows:
        raise ValueError("the file contains no JSON data")
    return rows, "jsonl"


def _is_record_list(v: Any) -> bool:
    return isinstance(v, list) and len(v) > 0 and all(isinstance(x, dict) for x in v)


DISCRIMINATORS = ("type", "kind", "record_type", "event_type", "entity", "entity_type", "doc_type", "object")


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") or "other"


def _is_scalar(v: Any) -> bool:
    return not isinstance(v, (dict, list))


def _split_by_type(name: str, records: List[Dict[str, Any]]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """
    A list that mixes different kinds of records ({"type": "payment", "amount": ...} next to
    {"type": "login", "device": ...}) is split into one table per kind when the kinds really have
    different fields; records of one shape stay in a single table.
    """
    if len(records) < 2:
        return [(name, records)]
    for key in DISCRIMINATORS:
        values = [r.get(key) for r in records]
        present = [v for v in values if _is_scalar(v) and v is not None]
        kinds = sorted({str(v) for v in present})
        if len(present) < 0.9 * len(records) or not 2 <= len(kinds) <= 12:
            continue
        fields = {k: set() for k in kinds}
        for r in records:
            if _is_scalar(r.get(key)) and r.get(key) is not None:
                fields[str(r[key])] |= set(r) - {key}
        pairs = [(a, b) for i, a in enumerate(kinds) for b in kinds[i + 1:]]
        overlap = sum(len(fields[a] & fields[b]) / max(1, len(fields[a] | fields[b])) for a, b in pairs) / len(pairs)
        if overlap >= 0.6:
            return [(name, records)]
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            v = r.get(key)
            groups.setdefault(_slug(v) if _is_scalar(v) and v is not None else "other", []).append(r)
        return [(f"{name}_{k}", g) for k, g in groups.items()]
    return [(name, records)]


def _top_level_tables(doc: Any, base: str) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """
    Every collection in the document becomes a table:
    - a list of objects            -> table named after its key (split by record type if mixed)
    - an object of objects          -> table with a "key" column (records keyed by id)
    - a list of plain values        -> one-column table ("value")
    - remaining single values and small objects (company name, settings...) -> one-row <base>_info table
    """
    if isinstance(doc, list):
        objects = [x for x in doc if isinstance(x, dict)]
        values = [x for x in doc if not isinstance(x, dict)]
        out = _split_by_type(base, objects) if objects else []
        if values:
            out.append((f"{base}_values" if objects else base,
                        [{"value": x if _is_scalar(x) else json.dumps(x, ensure_ascii=False)} for x in values]))
        return out or [(base, [{"value": None}])]
    if not isinstance(doc, dict):
        return [(base, [{"value": doc}])]

    collections, rest = [], {}
    for k, v in doc.items():
        if _is_record_list(v):
            collections += _split_by_type(str(k), v)
        elif isinstance(v, dict) and len(v) > 1 and all(isinstance(x, dict) for x in v.values()):
            # Records keyed by id: the key becomes <entity>_id (products -> product_id)
            key_col = re.sub(r"(ies)$", "y", re.sub(r"(?<!s)s$", "", _slug(k))) + "_id"
            if any(key_col in vv for vv in v.values()):
                key_col = "key"
            collections.append((str(k), [{key_col: kk, **vv} for kk, vv in v.items()]))
        elif isinstance(v, list) and v and all(_is_scalar(x) for x in v) and len(v) > 3:
            collections.append((str(k), [{"value": x} for x in v]))
        else:
            rest[k] = v
    if not collections:
        if doc and all(isinstance(v, dict) for v in doc.values()):
            return [(base, [{"key": k, **v} for k, v in doc.items()])]
        return [(base, [doc])]
    if rest:
        collections.insert(0, (f"{base}_info", [rest]))
    return collections


def _flatten(obj: Dict[str, Any], prefix: str, depth: int, row: Dict[str, Any],
             children: Dict[str, List[Dict[str, Any]]]) -> None:
    for key, value in obj.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, dict):
            if depth < MAX_DEPTH:
                _flatten(value, name, depth + 1, row, children)
            else:
                row[name] = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, list):
            if _is_record_list(value) and depth < MAX_DEPTH:
                children.setdefault(name, []).extend(value)
            elif all(not isinstance(x, (dict, list)) for x in value):
                row[name] = ", ".join("" if x is None else str(x) for x in value)
            else:
                row[name] = json.dumps(value, ensure_ascii=False)
        else:
            row[name] = value


def _key_column(frame: pd.DataFrame, table: str) -> Optional[str]:
    base = re.sub(r"s$", "", table.split("_")[-1].lower())
    candidates = ["id", f"{base}_id", f"{base}id"] + [c for c in frame.columns if str(c).lower().endswith("_id")]
    for c in candidates:
        for col in frame.columns:
            if str(col).lower() == c and frame[col].notna().all() and frame[col].is_unique:
                return col
    return None


def _build(table: str, records: List[Dict[str, Any]], depth: int, out: List[TableSpec],
           parent: Optional[Tuple[str, str, str]] = None, parent_values: Optional[List[Any]] = None) -> None:
    rows, child_rows = [], {}
    for i, rec in enumerate(records):
        row: Dict[str, Any] = {}
        kids: Dict[str, List[Dict[str, Any]]] = {}
        _flatten(rec, "", depth, row, kids)
        rows.append(row)
        for name, items in kids.items():
            child_rows.setdefault(name, []).append((i, items))
    frame = pd.DataFrame(rows)
    # A list that is a child table for some records but empty ([]) for others must not also leave
    # an empty text column behind in the parent
    for name in child_rows:
        if name in frame.columns and frame[name].fillna("").astype(str).str.strip().eq("").all():
            frame = frame.drop(columns=[name])
    fks = []
    if parent is not None:
        link, ref_table, ref_col = parent
        if link in frame.columns:
            link = "parent_" + link
        frame.insert(0, link, parent_values)
        fks.append({"column": link, "ref_table": ref_table, "ref_column": ref_col})
    key = _key_column(frame, table)
    if key is None and child_rows:
        frame.insert(0, "record_id", range(1, len(frame) + 1))
        key = "record_id"
    out.append(TableSpec(table, frame, key, fks))
    for name, groups in child_rows.items():
        child_table = f"{table}_{name}"
        entity = re.sub(r"s$", "", table.split("_")[-1])
        # Reuse the parent's key name (emp_id, order_id); generic names get the parent's prefix
        link = f"{entity}_{key}" if key.lower() in ("id", "record_id", "key") else key
        items, values = [], []
        for i, group in groups:
            for item in group:
                items.append(item)
                values.append(frame.iloc[i][key])
        _build(child_table, items, depth + 1, out, (link, table, key), values)


def json_to_tables(path: Path, base_name: str, taken: Optional[set] = None) -> Tuple[List[TableSpec], str]:
    """
    Converts one JSON / JSON Lines file into table specs (parents before children).
    `taken` holds names of existing tables that came from other files; a collection whose name
    would overwrite one of them is prefixed with the file name instead.
    """
    doc, fmt = load_json_records(path)
    taken = {t.lower() for t in (taken or set())}
    out: List[TableSpec] = []
    for name, records in _top_level_tables(doc, base_name):
        clean = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or base_name
        if clean in taken and not clean.startswith(base_name):
            name = f"{base_name}_{clean}"
        _build(name, records, 0, out)
    return out, fmt
