"""
Column-level access locks.

A user can lock individual columns (for example a salary column) from the Mounted Tables page.
A locked column is private:
- its values are never shown to the language model (schema prompt, sample rows, value lists);
- any statement that reads, filters on, aggregates, joins on, writes or drops it is refused
  before it reaches the database, with an error naming the column;
- SELECT * is narrowed to the unlocked columns instead of being refused, because the user did
  not ask for the private column.

Locks are stored in a small JSON file next to the SQLite database so they survive restarts.
Column references are resolved to their source table with sqlglot's scope analysis, so a
locked employees.salary does not block managers.salary.
Zero emojis used in this file.
"""

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope


class ColumnLockRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)
        # lower-case table -> {lower-case column: display name}
        self._locks: Dict[str, Dict[str, str]] = {}
        self._table_names: Dict[str, str] = {}
        self._load()

    # ------------------------------------------------------------------ storage

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except Exception:
            return
        for table, cols in (data.get("locks") or {}).items():
            for col in cols:
                self._add(table, col)

    def _save(self) -> None:
        data = {"locks": {self._table_names[t]: sorted(c.values()) for t, c in self._locks.items() if c}}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2))
        except Exception:
            pass

    def _add(self, table: str, column: str) -> None:
        t = table.lower()
        self._table_names[t] = table
        self._locks.setdefault(t, {})[column.lower()] = column

    # ------------------------------------------------------------------ queries and updates

    def set_lock(self, table: str, column: str, locked: bool) -> None:
        if locked:
            self._add(table, column)
        else:
            cols = self._locks.get(table.lower(), {})
            cols.pop(column.lower(), None)
            if not cols:
                self._locks.pop(table.lower(), None)
        self._save()

    def is_locked(self, table: str, column: str) -> bool:
        return column.lower() in self._locks.get(str(table).lower(), {})

    def locked_columns(self, table: str) -> List[str]:
        return sorted(self._locks.get(str(table).lower(), {}).values())

    def all_locks(self) -> Dict[str, List[str]]:
        return {self._table_names[t]: sorted(c.values()) for t, c in self._locks.items() if c}

    def has_locks(self) -> bool:
        return any(self._locks.values())

    def drop_table(self, table: str) -> None:
        if self._locks.pop(str(table).lower(), None) is not None:
            self._save()

    def clear(self) -> None:
        self._locks.clear()
        self._save()

    # ------------------------------------------------------------------ SQL checks

    def check_sql(self, sql: str, table_columns: Dict[str, Iterable[str]]) -> Tuple[List[Tuple[str, str]], Optional[str]]:
        """
        Returns (violations, rewritten_sql).
        violations: (table, column) pairs of locked columns the statement uses; empty if none.
        rewritten_sql: the statement with SELECT * narrowed to unlocked columns, or None when
        no rewrite was needed. Unparseable SQL is checked by name, conservatively.
        """
        if not self.has_locks() or not sql or not sql.strip():
            return [], None
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except Exception:
            return self._name_check(sql, table_columns), None
        if tree is None:
            return [], None
        tables_in_sql = {t.name.lower() for t in tree.find_all(exp.Table)}
        if not any(self._locks.get(t) for t in tables_in_sql):
            return [], None

        if not isinstance(tree, (exp.Select, exp.Union, exp.Subquery)):
            # UPDATE / INSERT / DELETE / ALTER / DROP and anything else that is not a plain read
            return self._write_check(tree, table_columns), None
        return self._select_check(tree, table_columns)

    def _real_name(self, table: str, table_columns: Dict[str, Iterable[str]]) -> Optional[str]:
        for name in table_columns:
            if name.lower() == table.lower():
                return name
        return None

    def _select_check(self, tree: exp.Expression, table_columns: Dict[str, Iterable[str]]):
        # Qualify against a schema WITHOUT the locked columns: SELECT * then expands to the
        # unlocked columns only, and any explicit reference to a locked column stays
        # unresolved (or keeps its explicit table prefix), which is how it is detected below.
        schema = {}
        for t, cols in table_columns.items():
            schema[t] = {c: "TEXT" for c in cols if not self.is_locked(t, c)}
        had_star = any(isinstance(s, exp.Star) or (isinstance(s, exp.Column) and isinstance(s.this, exp.Star))
                       for sel in tree.find_all(exp.Select) for s in sel.expressions)
        try:
            qualified = qualify(tree.copy(), schema=schema, dialect="sqlite", validate_qualify_columns=False,
                                quote_identifiers=False, identify=False)
        except Exception:
            return self._name_check(tree.sql(dialect="sqlite"), table_columns), None

        violations: List[Tuple[str, str]] = []
        for scope in traverse_scope(qualified):
            base_tables = {alias: src.name for alias, src in scope.sources.items() if isinstance(src, exp.Table)}
            for col in scope.columns:
                name = col.name
                if not name:
                    continue
                if col.table and col.table in base_tables:
                    t = base_tables[col.table]
                    if self.is_locked(t, name):
                        violations.append((self._real_name(t, table_columns) or t, name))
                elif not col.table:
                    # Unresolved: an unlocked table would have claimed it, so it belongs to a locked one
                    for t in base_tables.values():
                        if self.is_locked(t, name):
                            violations.append((self._real_name(t, table_columns) or t, name))
                            break
        violations = list(dict.fromkeys(violations))
        if violations:
            return violations, None
        if had_star:
            star_tables = {s.name.lower() for s in qualified.find_all(exp.Table)}
            if any(self._locks.get(t) for t in star_tables):
                return [], qualified.sql(dialect="sqlite")
        return [], None

    def _write_check(self, tree: exp.Expression, table_columns: Dict[str, Iterable[str]]) -> List[Tuple[str, str]]:
        tables = [t.name for t in tree.find_all(exp.Table)]
        locked = {}
        for t in tables:
            for c in self.locked_columns(t):
                locked.setdefault(c.lower(), (self._real_name(t, table_columns) or t, c))
        if not locked:
            return []
        hits = []
        for col in tree.find_all(exp.Column):
            if col.name and col.name.lower() in locked:
                hits.append(locked[col.name.lower()])
        for ident in tree.find_all(exp.Identifier):
            # ALTER TABLE ... DROP/RENAME COLUMN and INSERT column lists use bare identifiers
            parent = ident.parent
            if ident.name.lower() in locked and not isinstance(parent, (exp.Table, exp.Column)):
                hits.append(locked[ident.name.lower()])
        if isinstance(tree, exp.Insert) and not isinstance(tree.this, exp.Schema):
            # INSERT INTO t VALUES (...) writes every column, the locked ones included
            target = tree.this.name if isinstance(tree.this, exp.Table) else ""
            for c in self.locked_columns(target):
                hits.append((self._real_name(target, table_columns) or target, c))
        return list(dict.fromkeys(hits))

    def _name_check(self, sql: str, table_columns: Dict[str, Iterable[str]]) -> List[Tuple[str, str]]:
        low = sql.lower()
        hits = []
        for t, cols in self._locks.items():
            if t in low:
                for c, display in cols.items():
                    if c in low:
                        hits.append((self._table_names[t], display))
        return hits

    @staticmethod
    def describe_violation(violations: List[Tuple[str, str]]) -> str:
        cols = ", ".join(f"{t}.{c}" for t, c in violations)
        noun = "column is" if len(violations) == 1 else "columns are"
        return (f"Access denied: the {noun} locked as private ({cols}). This request needs locked data, so it "
                f"was not run. Unlock the column on the Mounted Tables page to allow it.")
