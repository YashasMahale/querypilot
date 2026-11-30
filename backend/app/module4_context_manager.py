"""
Module 4: Multi-Turn Conversational Context and Dialogue State Manager.

Keeps a fixed sliding window of the last W turns per session (W = 6 by default).
For every new question it decides whether the question is a follow-up to a turn
inside that window and, if so, what it refers to:

- scope:      "those", "them", "their" ... -> the rows the earlier turn returned or changed
- refine:     "sort by salary", "only the ones above 80000", "top 3" -> same rows, one more step
- substitute: "what about Finance?", "same for Mumbai" -> same question, one value swapped
- entity:     "that department", "the same manager" -> a value from the earlier result
- weak:       no table named and no cue -> inherits the table only
- fresh:      a self-contained question (possibly on another table)

A scope is stored per turn as plain SQL conditions on one table (or as a list of
primary-key values when the earlier statement had a LIMIT, a join, or was a write).
enforce_scope() checks that follow-up SQL still carries that scope and adds it when
the generator dropped it, so Read-to-Write sequences ("show X" -> "raise their
salary") cannot silently turn into whole-table writes.

Turns older than the window are evicted and can no longer be referred to.
Zero emojis used in this file.
"""

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

DEFAULT_WINDOW = 100
MAX_SCOPE_IDS = 200

FOLLOW_UP_KINDS = ("scope", "refine", "substitute", "entity", "weak")

# Demonstratives that almost always point back at an earlier result
_STRONG_REF_RE = re.compile(
    r"\b(those|these|them|of them|among them|the same ones|the ones|the above|"
    r"(?:that|this|the|previous|last|same) (?:list|result|results|rows|records|set|selection|output)|"
    r"previous results?|listed above|shown above)\b"
)
# Pronouns that point back only when the question itself has no antecedent before them
_WEAK_REF_RE = re.compile(r"\b(their|theirs|they|its|it|his|her|hers|he|she|him)\b")
_ENTITY_REF_RE = re.compile(r"\b(that|this|the same|said)\s+([a-z_]+)")
_SUBSTITUTE_RE = re.compile(
    r"(\bwhat about\b|\bhow about\b|\binstead\b|\brather than\b|\bthis time\b|\bswitch to\b|"
    r"\bsame (?:thing |query |question |one )?(?:for|but|with|in)\b|^(?:and|now|then) (?:for|in)\b)"
)
# "for Finance", "in Mumbai?" - a bare prepositional phrase swaps one value of the previous question
_SUBSTITUTE_SHORT_RE = re.compile(r"^(?:for|in) (?!which\b|what\b|how\b|each\b|every\b|all\b)[^,?]{1,40}\??$")
# "And the West?", "And Kolkata?" - a bare "and <value>" repeats the previous question for another value
_AND_VALUE_RE = re.compile(
    r"^(?:and|or)\s+(?!only\b|just\b|also\b|then\b|sort|order|group|how\b|who\b|which\b|what\b|where\b|"
    r"when\b|above\b|below\b|more\b|less\b|over\b|under\b|with\b|without\b|not\b|top\b|bottom\b|by\b|"
    r"greater\b|fewer\b|at least\b|at most\b)[^,]{1,30}\??$"
)
# Openers that continue the previous question even when the table is named again
_CONTINUE_LEAD_RE = re.compile(r"^(and|also|now|only|just|but|then)\b")
# Openers that continue it when the question names no table of its own
_REFINE_LEAD_RE = re.compile(
    r"^(and|also|now|only|just|but|then|plus|sort|order|group|rank|filter|limit|exclude|excluding|"
    r"except|keep|narrow|restrict|among|top|bottom|first|last|ascending|descending|by|with|without|"
    r"show only|show just|display only|list only|how many|count)\b"
)
_WRITE_VERB_RE = re.compile(
    r"^(please\s+)?(delete|remove|drop|update|change|set|increase|decrease|raise|reduce|lower|give|mark|"
    r"rename|edit|modify|promote|double|halve|cut|bump)\b"
)
_GENERIC_ENTITY_NOUNS = {"one", "person", "item", "row", "record", "entry", "guy", "value"}
_NAME_STOPWORDS = {"id", "name", "date", "of", "the", "is", "no", "num", "number", "code"}



_ORDINALS = {"first": 1, "1st": 1, "initial": 1, "original": 1, "opening": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
             "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6, "seventh": 7, "7th": 7,
             "eighth": 8, "8th": 8, "ninth": 9, "9th": 9, "tenth": 10, "10th": 10}
_TURN_REF_RE = re.compile(
    r"\b(?:my|the|that)\s+(?:very\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|1st|2nd|3rd|4th|5th|"
    r"6th|7th|8th|9th|10th|initial|original|opening|last|previous|latest|most recent)\s+(question|query|request|turn|result|answer)\b"
    r"|\b(?:question|turn|query)\s+(?:no\.?\s*|number\s*|#\s*)?(\d{1,3})\b"
)

class TurnRecord(BaseModel):
    turn_index: int
    user_query: str
    enriched_query: str = ""
    sql_query: str
    op_type: str
    statement_kind: str = "SELECT"
    follow_up_kind: str = "fresh"
    active_tables: List[str] = Field(default_factory=list)
    # Scope of the turn: one table plus the conditions that pick its rows
    scope_table: Optional[str] = None
    active_where_filters: List[str] = Field(default_factory=list)
    scope_uses_ids: bool = False
    is_aggregate: bool = False
    has_limit: bool = False
    id_column: Optional[str] = None
    returned_row_ids: List[Any] = Field(default_factory=list)
    mutated_row_ids: List[Any] = Field(default_factory=list)
    row_count: int = 0
    summary: str = ""


class ContextResolution(BaseModel):
    kind: str = "fresh"
    is_follow_up: bool = False
    is_intent_shift: bool = False
    cue: str = ""
    anchor_turn: Optional[int] = None
    anchor_question: str = ""
    anchor_sql: str = ""
    scope_table: Optional[str] = None
    scope_filters: List[str] = Field(default_factory=list)
    scope_uses_ids: bool = False
    enforce: bool = False
    active_tables: List[str] = Field(default_factory=list)
    enriched_query: str = ""
    prompt_block: str = ""


class DialogueStateGraph(BaseModel):
    session_id: str
    history: List[TurnRecord] = Field(default_factory=list)
    turn_counter: int = 0
    active_tables: List[str] = Field(default_factory=list)
    inherited_filters: List[str] = Field(default_factory=list)
    last_entity_id_map: Dict[str, List[Any]] = Field(default_factory=dict)


# --------------------------------------------------------------------------- SQL helpers

def _parse_one(sql: str) -> Optional[exp.Expression]:
    try:
        return sqlglot.parse_one((sql or "").strip().rstrip(";"), read="sqlite")
    except Exception:
        return None


def _flatten_and(node: Optional[exp.Expression]) -> List[exp.Expression]:
    if node is None:
        return []
    if isinstance(node, exp.Paren):
        return _flatten_and(node.this)
    if isinstance(node, exp.And):
        return _flatten_and(node.left) + _flatten_and(node.right)
    return [node]


def _unqualified(node: exp.Expression) -> exp.Expression:
    clone = node.copy()
    for col in clone.find_all(exp.Column):
        col.set("table", None)
        col.set("db", None)
        col.set("catalog", None)
    return clone


def _norm(node: exp.Expression) -> str:
    """
    Canonical text of a condition: no table qualifiers, no redundant parentheses, lower case.
    """
    clone = _unqualified(node)
    while isinstance(clone, exp.Paren):
        clone = clone.this
    return re.sub(r"\s+", " ", clone.sql(dialect="sqlite")).strip().lower()


def _sources(select: exp.Expression) -> List[exp.Expression]:
    """
    The relations a SELECT reads directly (FROM plus JOINs), without descending into subqueries.
    """
    out = []
    frm = select.args.get("from") or select.args.get("from_")
    if frm is not None and frm.this is not None:
        out.append(frm.this)
    for join in select.args.get("joins") or []:
        if join.this is not None:
            out.append(join.this)
    return out


def _signature(node: exp.Expression) -> Optional[Tuple[str, str]]:
    """
    (column, operator class) of a simple comparison, used to tell when a new filter
    replaces an inherited one on the same column ("above 50000" -> "only above 80000").
    """
    while isinstance(node, exp.Paren):
        node = node.this
    classes = {
        exp.EQ: "eq", exp.In: "eq", exp.Like: "eq", exp.ILike: "eq",
        exp.GT: "gt", exp.GTE: "gt", exp.LT: "lt", exp.LTE: "lt",
        exp.NEQ: "neq", exp.Between: "between",
    }
    op = classes.get(type(node))
    if not op:
        return None
    col = node.this if isinstance(node.this, exp.Column) else None
    other = node.args.get("expression")
    if col is None and isinstance(other, exp.Column):
        col = other
        op = {"gt": "lt", "lt": "gt"}.get(op, op)
    if col is None:
        return None
    return col.name.lower(), op


def _sql_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value) if isinstance(value, float) else str(value)
    return "'" + str(value).replace("'", "''") + "'"


def infer_primary_key(table: str, table_meta: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """
    Picks the column that identifies a row: unique, never null, preferably '<entity>_id'.
    """
    meta = table_meta.get(table) or {}
    columns = meta.get("columns") or []
    ratios = meta.get("unique_ratios") or {}
    stats = meta.get("column_stats") or {}
    if not columns or not meta.get("row_count"):
        return None

    def is_key(col: str) -> bool:
        return ratios.get(col, 0) >= 0.999 and not (stats.get(col) or {}).get("nulls")

    base = re.sub(r"(_cleaned|_clean|_final|_data|_v\d+|\d+)+$", "", table.lower()).strip("_")
    singular = base[:-3] + "y" if base.endswith("ies") else (base[:-1] if base.endswith("s") else base)
    preferred = [f"{singular}_id", f"{base}_id", "id", f"{singular[:3]}_id"]
    for cand in preferred:
        if cand in columns and is_key(cand):
            return cand
    id_like = [c for c in columns if (c == "id" or c.endswith("_id")) and is_key(c)]
    if id_like:
        return id_like[0]
    return columns[0] if is_key(columns[0]) else None


class SQLScope(BaseModel):
    statement_kind: str = "OTHER"
    tables: List[str] = Field(default_factory=list)
    scope_table: Optional[str] = None
    filters: List[str] = Field(default_factory=list)
    portable: bool = False
    is_aggregate: bool = False
    has_limit: bool = False
    id_query: Optional[str] = None


def analyze_sql(sql: str, table_meta: Dict[str, Dict[str, Any]]) -> SQLScope:
    """
    Reads a verified statement and extracts its conversational scope: the main table,
    its row conditions, and whether those conditions can be reused as-is on that table
    ("portable": single table, no subquery, no LIMIT needed to reproduce the rows).
    """
    scope = SQLScope()
    tree = _parse_one(sql)
    if tree is None:
        return scope

    known = {t.lower(): t for t in table_meta.keys()}
    seen: List[str] = []
    for tbl in tree.find_all(exp.Table):
        name = known.get((tbl.name or "").lower())
        if name and name not in seen:
            seen.append(name)
    scope.tables = seen

    kinds = ((exp.Select, "SELECT"), (exp.Update, "UPDATE"), (exp.Delete, "DELETE"), (exp.Insert, "INSERT"),
             (exp.Alter, "ALTER"), (exp.Drop, "DROP"), (exp.Create, "CREATE"))
    scope.statement_kind = next((name for cls, name in kinds if isinstance(tree, cls)), "OTHER")

    if scope.statement_kind in ("UPDATE", "DELETE"):
        target = tree.this
        name = known.get((target.name or "").lower()) if isinstance(target, exp.Table) else None
        if not name:
            return scope
        scope.scope_table = name
        where = tree.args.get("where")
        conjuncts = _flatten_and(where.this) if where is not None else []
        scope.portable = not any(c.find(exp.Select) for c in conjuncts)
        if scope.portable:
            scope.filters = [_unqualified(c).sql(dialect="sqlite") for c in conjuncts]
        return scope

    if scope.statement_kind == "INSERT":
        target = tree.this
        if isinstance(target, exp.Schema):
            target = target.this
        if isinstance(target, exp.Table):
            scope.scope_table = known.get((target.name or "").lower())
        return scope

    if scope.statement_kind != "SELECT":
        if seen:
            scope.scope_table = seen[0]
        return scope

    sources = _sources(tree)
    if not sources or not isinstance(sources[0], exp.Table):
        return scope
    base = known.get((sources[0].name or "").lower())
    if not base:
        return scope
    scope.scope_table = base
    base_alias = (sources[0].alias_or_name or base).lower()
    base_cols = {c.lower() for c in (table_meta.get(base) or {}).get("columns", [])}

    scope.has_limit = tree.args.get("limit") is not None or tree.args.get("offset") is not None
    scope.is_aggregate = bool(
        tree.args.get("group") or tree.args.get("having") or tree.args.get("distinct")
        or any(e.find(exp.AggFunc) for e in tree.expressions)
    )

    where = tree.args.get("where")
    conjuncts = _flatten_and(where.this) if where is not None else []
    single_source = len(sources) == 1

    def on_base(cond: exp.Expression) -> bool:
        if cond.find(exp.Select):
            return False
        for col in cond.find_all(exp.Column):
            qualifier = (col.table or "").lower()
            if qualifier and qualifier not in (base_alias, base.lower()):
                return False
            if col.name.lower() not in base_cols:
                return False
        return True

    all_on_base = all(on_base(c) for c in conjuncts)
    scope.portable = single_source and all_on_base
    if scope.portable:
        scope.filters = [_unqualified(c).sql(dialect="sqlite") for c in conjuncts]

    # Row sets that cannot be reproduced from conditions alone are pinned by primary key
    pk = infer_primary_key(base, table_meta)
    if pk and not scope.is_aggregate and (scope.has_limit or not scope.portable):
        try:
            id_tree = tree.copy()
            id_tree.set("expressions", [exp.column(pk, table=sources[0].alias_or_name if not single_source or sources[0].alias else None)])
            scope.id_query = id_tree.sql(dialect="sqlite")
        except Exception:
            scope.id_query = None
    return scope


def write_target_id_query(sql: str, table_meta: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """
    For an UPDATE, the SELECT that lists the primary keys of the rows it is about to change.
    Run before the write: afterwards its own WHERE may no longer match those rows.
    """
    tree = _parse_one(sql)
    if not isinstance(tree, exp.Update) or not isinstance(tree.this, exp.Table):
        return None
    known = {t.lower(): t for t in table_meta.keys()}
    table = known.get((tree.this.name or "").lower())
    pk = infer_primary_key(table, table_meta) if table else None
    if not pk:
        return None
    query = exp.select(exp.column(pk)).from_(tree.this.copy())
    where = tree.args.get("where")
    if where is not None:
        query.set("where", where.copy())
    return query.sql(dialect="sqlite")


def write_coverage_queries(sql: str) -> Optional[Tuple[str, str]]:
    """
    For an UPDATE or DELETE with a WHERE clause: (count of rows it would touch, count of all rows).
    Lets the caller notice a filter that matches the whole table (salary > 0, id IS NOT NULL).
    """
    tree = _parse_one(sql)
    if not isinstance(tree, (exp.Update, exp.Delete)) or not isinstance(tree.this, exp.Table):
        return None
    where = tree.args.get("where")
    if where is None:
        return None
    total = exp.select(exp.Count(this=exp.Star())).from_(tree.this.copy())
    touched = total.copy()
    touched.set("where", where.copy())
    return touched.sql(dialect="sqlite"), total.sql(dialect="sqlite")


def enforce_scope(
    sql: str,
    scope_table: Optional[str],
    scope_filters: List[str],
    allow_override: bool = False
) -> Tuple[str, str]:
    """
    Makes sure follow-up SQL still restricts 'scope_table' to the inherited rows.
    Returns (sql, status):
      present    - every inherited condition is already there
      injected   - missing conditions were added with AND (sql is the rewritten statement)
      no_table   - the statement never reads the scope table, so nothing could be added
      skipped    - nothing to enforce, or a statement kind that has no row scope
    With allow_override a new condition on the same column and direction replaces the
    inherited one instead of being intersected with it.
    """
    if not scope_table or not scope_filters:
        return sql, "skipped"
    tree = _parse_one(sql)
    if tree is None or isinstance(tree, (exp.Insert, exp.Alter, exp.Drop, exp.Create, exp.Command)):
        return sql, "skipped"

    wanted: List[exp.Expression] = []
    for text in scope_filters:
        try:
            wanted.append(sqlglot.parse_one(text, read="sqlite", into=exp.Condition))
        except Exception:
            continue
    if not wanted:
        return sql, "skipped"

    target: Optional[exp.Expression] = None
    qualifier: Optional[str] = None
    if isinstance(tree, (exp.Update, exp.Delete)):
        tbl = tree.this
        if isinstance(tbl, exp.Table) and (tbl.name or "").lower() == scope_table.lower():
            target = tree
            qualifier = tbl.alias or None
    if target is None:
        for select in tree.find_all(exp.Select):
            sources = _sources(select)
            match = next(
                (s for s in sources if isinstance(s, exp.Table) and (s.name or "").lower() == scope_table.lower()),
                None
            )
            if match is not None:
                target = select
                qualifier = match.alias_or_name if (len(sources) > 1 or match.alias) else None
                break
    if target is None:
        return sql, "no_table"

    where = target.args.get("where")
    existing = _flatten_and(where.this) if where is not None else []
    existing_norm = {_norm(c) for c in existing}
    existing_sigs = {s for s in (_signature(c) for c in existing) if s}

    missing: List[exp.Expression] = []
    for cond in wanted:
        if _norm(cond) in existing_norm:
            continue
        sig = _signature(cond)
        if allow_override and sig and sig in existing_sigs:
            continue
        missing.append(cond)
    if not missing:
        return sql, "present"

    for cond in missing:
        cond = cond.copy()
        if qualifier:
            for col in cond.find_all(exp.Column):
                if not col.table:
                    col.set("table", exp.to_identifier(qualifier))
        current = target.args.get("where")
        if current is None:
            target.set("where", exp.Where(this=cond))
        else:
            left = current.this
            if isinstance(left, exp.Or):
                left = exp.Paren(this=left)
            if isinstance(cond, exp.Or):
                cond = exp.Paren(this=cond)
            target.set("where", exp.Where(this=exp.And(this=left, expression=cond)))

    try:
        rewritten = tree.sql(dialect="sqlite")
        if sqlglot.parse_one(rewritten, read="sqlite") is None:
            return sql, "skipped"
    except Exception:
        return sql, "skipped"
    return rewritten + ";", "injected"


# --------------------------------------------------------------------------- engine

class DeepConversationalContextEngine:
    def __init__(self, sliding_window_w: int = DEFAULT_WINDOW):
        self.w = max(1, int(sliding_window_w))
        self.sessions: Dict[str, DialogueStateGraph] = {}

    def get_or_create_session(self, session_id: str) -> DialogueStateGraph:
        if session_id not in self.sessions:
            self.sessions[session_id] = DialogueStateGraph(session_id=session_id)
        return self.sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # ----------------------------------------------------------------- mentions

    @staticmethod
    def _entity_terms(table: str) -> List[str]:
        base = re.sub(r"(_cleaned|_clean|_final|_data|_v\d+|\d+)+$", "", table.lower()).strip("_")
        singular = base[:-3] + "y" if base.endswith("ies") else (base[:-1] if base.endswith("s") else base)
        terms = {table.lower(), base, singular, singular + "s"}
        if singular.endswith("y"):
            terms.add(singular[:-1] + "ies")
        return [t for t in terms if len(t) >= 3]

    def _table_mentions(self, query: str, tables: List[str]) -> List[Tuple[int, str]]:
        q = re.sub(r"['’]s\b", " ", query.lower())
        found = []
        for tbl in tables:
            best = -1
            for term in self._entity_terms(tbl):
                m = re.search(rf"\b{re.escape(term)}\b", q)
                if m and (best == -1 or m.start() < best):
                    best = m.start()
            if best != -1:
                found.append((best, tbl))
        return sorted(found)

    @staticmethod
    def _entity_nouns(table_meta: Dict[str, Dict[str, Any]]) -> set:
        nouns = set(_GENERIC_ENTITY_NOUNS)
        for tbl, meta in table_meta.items():
            for term in DeepConversationalContextEngine._entity_terms(tbl):
                nouns.add(term)
            for col in meta.get("columns", []):
                for part in col.lower().split("_"):
                    if len(part) >= 3 and part not in _NAME_STOPWORDS:
                        nouns.add(part)
        return nouns

    def detect_intent_shift(self, query: str, active_tables: List[str], all_known_tables: List[str]) -> bool:
        """
        True when the question names a table outside the active ones and has no back-reference.
        """
        q = query.lower().strip()
        if _STRONG_REF_RE.search(q):
            return False
        mentioned = [t for _, t in self._table_mentions(q, all_known_tables)]
        return bool(mentioned) and not any(t in active_tables for t in mentioned)

    # ----------------------------------------------------------------- resolution

    @staticmethod
    def _turn_by_reference(match, session) -> Optional[TurnRecord]:
        """The turn an explicit reference points to, if it is still inside the window."""
        if not session.history:
            return None
        word = (match.group(1) or "").lower()
        number = match.group(3)
        if number:
            index = int(number)
        elif word in ("last", "previous", "latest", "most recent"):
            return session.history[-1]
        else:
            index = _ORDINALS.get(word)
        if not index:
            return None
        return next((t for t in session.history if t.turn_index == index), None)

    def resolve_context(
        self,
        session_id: str,
        raw_query: str,
        table_meta: Any = None
    ) -> ContextResolution:
        """
        Classifies the new question against the turns still inside the window and returns
        what it inherits. 'table_meta' is the ingestor metadata (a plain list of table
        names is also accepted).
        """
        if isinstance(table_meta, (list, tuple, set)):
            table_meta = {t: {} for t in table_meta}
        table_meta = table_meta or {}
        tables = list(table_meta.keys())
        session = self.get_or_create_session(session_id)
        q = raw_query.strip()
        q_low = re.sub(r"\s+", " ", q.lower())
        mentions = self._table_mentions(q_low, tables)
        mentioned = [t for _, t in mentions]

        res = ContextResolution(enriched_query=q, active_tables=mentioned)
        if not session.history:
            return res

        last = session.history[-1]
        tokens = re.findall(r"[a-z0-9_']+", q_low)
        first_mention_pos = mentions[0][0] if mentions else None

        kind, cue = "fresh", ""
        strong = _STRONG_REF_RE.search(q_low)
        weak = _WEAK_REF_RE.search(q_low)
        entity = None
        nouns = self._entity_nouns(table_meta)
        for m in _ENTITY_REF_RE.finditer(q_low):
            if m.group(2) in nouns and not _STRONG_REF_RE.match(m.group(0)):
                entity = m
                break

        if strong:
            kind, cue = "scope", strong.group(0)
        elif weak and (first_mention_pos is None or first_mention_pos > weak.start()):
            kind, cue = "scope", weak.group(0)
        elif entity:
            # "Delete that employee" right after a one-row employees result acts on that very row
            # (scope); "who works in that department?" only needs a value from the result (entity)
            same_table = bool(last.scope_table) and entity.group(2) in self._entity_terms(last.scope_table)
            single_row = last.row_count == 1 or len(last.returned_row_ids) == 1
            kind = "scope" if same_table and single_row and _WRITE_VERB_RE.match(q_low) else "entity"
            cue = entity.group(0)
        elif _SUBSTITUTE_RE.search(q_low):
            kind, cue = "substitute", _SUBSTITUTE_RE.search(q_low).group(0).strip()
        elif _SUBSTITUTE_SHORT_RE.match(q_low) and len(tokens) <= 6:
            kind, cue = "substitute", q_low
        elif _AND_VALUE_RE.match(q_low) and len(tokens) <= 5:
            kind, cue = "substitute", q_low
        elif not mentioned:
            if _REFINE_LEAD_RE.match(q_low):
                kind, cue = "refine", _REFINE_LEAD_RE.match(q_low).group(0)
            elif len(tokens) <= 4:
                kind, cue = "refine", "short question"
            else:
                kind, cue = "weak", "no table named"
        elif _CONTINUE_LEAD_RE.match(q_low) and last.scope_table in mentioned:
            # The subject is restated, so earlier filters are offered to the model but never forced
            kind, cue = "weak", _CONTINUE_LEAD_RE.match(q_low).group(0)

        # An explicit reference to an earlier turn ("my first question", "question 2", "the
        # previous result") anchors the follow-up to exactly that turn, however far back it is
        ref = _TURN_REF_RE.search(q_low)
        ref_turn = self._turn_by_reference(ref, session) if ref else None
        if ref_turn is not None and kind in ("fresh", "weak", "refine", "entity", "substitute"):
            kind, cue = "scope", ref.group(0)

        if kind == "fresh":
            res.is_intent_shift = bool(mentioned) and not any(t in last.active_tables for t in mentioned)
            res.prompt_block = (
                "The new question is self-contained. Answer it on its own and do not carry over "
                "filters from earlier turns."
            )
            return res

        # Anchor: the newest turn in the window, or the newest one about the table the question names
        anchor = last
        if ref_turn is not None:
            anchor = ref_turn
        elif kind == "scope" and mentioned:
            anchor = next(
                (t for t in reversed(session.history) if t.scope_table in mentioned),
                last
            )

        res.kind = kind
        res.cue = cue
        res.is_follow_up = True
        res.anchor_turn = anchor.turn_index
        res.anchor_question = anchor.user_query
        res.anchor_sql = anchor.sql_query
        res.scope_table = anchor.scope_table
        res.scope_uses_ids = anchor.scope_uses_ids
        if kind in ("scope", "refine"):
            res.scope_filters = list(anchor.active_where_filters)
            res.enforce = bool(anchor.scope_table and res.scope_filters)
        ordered = ([anchor.scope_table] if anchor.scope_table else []) + anchor.active_tables + mentioned
        res.active_tables = list(dict.fromkeys(t for t in ordered if t))
        res.prompt_block = self._prompt_block(res, anchor)
        if anchor is not last:
            res.prompt_block += (
                f"\nThe question goes back to turn {anchor.turn_index}, not to the latest turn. Use ONLY the conditions "
                f"of turn {anchor.turn_index}; do not add filters that later turns introduced."
            )
        if res.enforce:
            res.enriched_query = f"{q} [scope: {anchor.scope_table} WHERE {' AND '.join(res.scope_filters)}]"
        return res

    @staticmethod
    def _prompt_block(res: ContextResolution, anchor: TurnRecord) -> str:
        t = f"turn {anchor.turn_index}"
        cond = " AND ".join(res.scope_filters)
        if res.kind == "scope":
            if anchor.scope_table and cond:
                return (
                    f"The new question is a follow-up to {t}. Words like \"those\", \"them\", \"their\", \"these\", "
                    f"\"it\" mean the rows of table {anchor.scope_table} that satisfy: {cond}\n"
                    f"Your SQL MUST keep that condition (combine it with AND in the WHERE clause) and then do what "
                    f"the new question asks. Use table {anchor.scope_table} unless the question needs another table."
                )
            if anchor.scope_table:
                return (
                    f"The new question is a follow-up to {t}. Words like \"those\", \"them\", \"their\" mean the rows "
                    f"that turn worked on in table {anchor.scope_table}. Start from that turn's SQL and keep its conditions."
                )
            return f"The new question is a follow-up to {t}. Start from that turn's SQL and keep its conditions."
        if res.kind == "refine":
            keep = f" Keep its existing conditions ({cond})." if cond else ""
            return (
                f"The new question refines {t}. Start from that turn's SQL and change only what the new question "
                f"asks for (an extra filter, a sort order, different columns, a limit, an aggregate).{keep}"
            )
        if res.kind == "substitute":
            return (
                f"The new question repeats {t} with one thing changed. Reuse that turn's SQL and replace only the "
                f"value or column the new question names; drop the old value it replaces and keep everything else."
            )
        if res.kind == "entity":
            return (
                f"\"{res.cue}\" refers to the result of {t} (shown above). Use the actual value(s) from that result "
                f"in your WHERE clause; do not repeat that turn's SQL unless the question asks for it."
            )
        table = f" The conversation is about table {anchor.scope_table}." if anchor.scope_table else ""
        return (
            f"The new question does not name a table.{table} If it clearly continues {t}, keep that turn's "
            f"conditions; otherwise answer it as a new question on that table."
        )

    # ----------------------------------------------------------------- recording

    def record_turn(
        self,
        session_id: str,
        raw_query: str,
        enriched_query: str = "",
        sql_query: str = "",
        op_type: str = "DQL",
        active_tables: Optional[List[str]] = None,
        active_where_filters: Optional[List[str]] = None,
        returned_row_ids: Optional[List[Any]] = None,
        mutated_row_ids: Optional[List[Any]] = None,
        summary: str = "",
        table_meta: Optional[Dict[str, Dict[str, Any]]] = None,
        result_df: Any = None,
        id_fetcher: Optional[Callable[[str], Optional[List[Any]]]] = None,
        follow_up_kind: str = "fresh"
    ) -> TurnRecord:
        """
        Stores a completed turn and derives its scope from the verified SQL.
        'result_df' is the turn's result (for writes: the RETURNING rows); 'id_fetcher'
        runs a read-only SELECT and returns its first column, used to pin row sets that
        conditions alone cannot reproduce (LIMIT, joins).
        """
        session = self.get_or_create_session(session_id)
        session.turn_counter += 1
        table_meta = table_meta or {}
        scope = analyze_sql(sql_query, table_meta) if table_meta else SQLScope()

        tables = scope.tables or list(active_tables or [])
        scope_table = scope.scope_table or (tables[0] if tables and not table_meta else None)
        filters = list(scope.filters) if table_meta else list(active_where_filters or [])
        uses_ids = False
        id_col = infer_primary_key(scope_table, table_meta) if scope_table and table_meta else None
        ids: Optional[List[Any]] = None
        row_count = len(result_df) if result_df is not None else 0
        is_write = scope.statement_kind in ("UPDATE", "DELETE", "INSERT")

        if id_col and scope.statement_kind == "UPDATE" and mutated_row_ids is not None:
            # A write can change the very values its WHERE tested, so the rows are pinned by key
            ids = list(mutated_row_ids)
        elif id_col and scope.statement_kind in ("UPDATE", "INSERT") and result_df is not None and id_col in getattr(result_df, "columns", []):
            ids = self._column_values(result_df, id_col)
        elif id_col and scope.statement_kind == "SELECT" and scope.id_query and id_fetcher is not None:
            try:
                ids = id_fetcher(scope.id_query)
            except Exception:
                ids = None

        if ids is not None:
            ids = list(dict.fromkeys(ids))

        if scope.statement_kind == "DELETE":
            filters = []
        elif ids is not None and len(ids) <= MAX_SCOPE_IDS:
            rendered = ", ".join(_sql_literal(v) for v in ids) if ids else "NULL"
            filters = [f"{id_col} IN ({rendered})"]
            uses_ids = True
        elif scope.statement_kind == "SELECT" and (scope.has_limit and not scope.is_aggregate):
            # Top-N rows that could not be pinned: conditions alone would widen the set
            filters = []

        if ids is None and result_df is not None and id_col and id_col in getattr(result_df, "columns", []):
            ids = self._column_values(result_df, id_col)[:MAX_SCOPE_IDS]

        record = TurnRecord(
            turn_index=session.turn_counter,
            user_query=raw_query,
            enriched_query=enriched_query or raw_query,
            sql_query=sql_query,
            op_type=op_type,
            statement_kind=scope.statement_kind if table_meta else ("SELECT" if op_type == "DQL" else "WRITE"),
            follow_up_kind=follow_up_kind,
            active_tables=tables,
            scope_table=scope_table,
            active_where_filters=filters,
            scope_uses_ids=uses_ids,
            is_aggregate=scope.is_aggregate,
            has_limit=scope.has_limit,
            id_column=id_col,
            returned_row_ids=(ids or []) if not is_write else list(returned_row_ids or []),
            mutated_row_ids=(ids or []) if is_write else list(mutated_row_ids or []),
            row_count=row_count,
            summary=summary
        )
        if not table_meta:
            record.returned_row_ids = list(returned_row_ids or [])
            record.mutated_row_ids = list(mutated_row_ids or [])

        session.history.append(record)
        # Fixed window: only the last W turns stay addressable
        while len(session.history) > self.w:
            session.history.pop(0)

        session.active_tables = tables
        session.inherited_filters = filters
        entity_ids = record.returned_row_ids or record.mutated_row_ids
        if entity_ids and scope_table:
            session.last_entity_id_map[scope_table] = entity_ids
        return record

    @staticmethod
    def _column_values(df: Any, col: str) -> List[Any]:
        data = df[col]
        if hasattr(data, "columns"):
            data = data.iloc[:, 0]
        return [v.item() if hasattr(v, "item") else v for v in data.dropna().tolist()]

    # ----------------------------------------------------------------- views

    def history_for_prompt(self, session_id: str, max_turns: Optional[int] = None,
                           verbatim_turns: Optional[int] = None,
                           token_budget: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Conversation history for the model, oldest first. The newest `verbatim_turns` turns are
        complete (question, SQL, result); older turns in the window are compact (question and SQL
        only, flagged "compact": True). If `token_budget` is given, the oldest compact turns are
        dropped until the history fits (about 4 characters per token); full turns are always kept.
        """
        session = self.get_or_create_session(session_id)
        n = self.w if max_turns is None else max(0, min(max_turns, self.w))
        if n == 0:
            return []
        turns = session.history[-n:]
        full = len(turns) if verbatim_turns is None else max(0, min(verbatim_turns, len(turns)))
        out = []
        for i, t in enumerate(turns):
            if i >= len(turns) - full:
                out.append({"turn": t.turn_index, "question": t.user_query, "sql": t.sql_query, "result": t.summary})
            else:
                sql = re.sub(r"\s+", " ", t.sql_query or "")
                out.append({"turn": t.turn_index, "question": t.user_query,
                            "sql": sql if len(sql) <= 300 else sql[:297] + "...", "compact": True})
        if token_budget:
            def cost(h):
                return (len(h["question"]) + len(h.get("sql") or "") + len(h.get("result") or "") + 24) // 4
            total = sum(cost(h) for h in out)
            while total > token_budget and out and out[0].get("compact"):
                total -= cost(out.pop(0))
        return out

    def get_session_summary(self, session_id: str) -> Dict[str, Any]:
        session = self.get_or_create_session(session_id)
        return {
            "session_id": session_id,
            "turn_count": len(session.history),
            "total_turns_seen": session.turn_counter,
            "window_size": self.w,
            "active_tables": session.active_tables,
            "inherited_filters": session.inherited_filters,
            "last_mutated_ids": session.history[-1].mutated_row_ids if session.history else [],
            "history": [t.model_dump() for t in session.history]
        }
