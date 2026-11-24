"""
Module 1: CSV Ingestion, Relational Schema Inference, and Column Filtering.
Handles CSV sanitization, SQLite mounting, foreign key inference,
lexical/fuzzy schema filtering, and compact DDL serialization.
Zero emojis used in this file.
"""

import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
from rapidfuzz import fuzz



def _json_safe(obj: Any) -> Any:
    """Recursively replaces NaN, infinity and pandas NA with None and numpy scalars with Python values."""
    import math
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            obj = obj.item()
        except Exception:
            pass
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    try:
        if obj is pd.NA or obj is pd.NaT:
            return None
    except Exception:
        pass
    return obj

def _decode_text(raw: bytes) -> str:
    """SQLite text that is not valid UTF-8 (common in imported data) must not break a query."""
    return raw.decode("utf-8", errors="replace")

class CSVSchemaIngestor:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.table_metadata: Dict[str, Dict[str, Any]] = {}
        self.inferred_joins: List[Dict[str, str]] = []
        # Private columns the user locked; stored next to the database file
        from .column_locks import ColumnLockRegistry
        self.column_locks = ColumnLockRegistry(Path(db_path).with_name(f"{Path(db_path).stem}_column_locks.json"))

    # Source file and format of tables that did not come from a CSV (kept across restarts)
    def _sources_path(self) -> Path:
        return Path(self.db_path).with_name(f"{Path(self.db_path).stem}_table_sources.json")

    def _load_sources(self) -> Dict[str, Dict[str, str]]:
        try:
            import json as _json
            return _json.loads(self._sources_path().read_text())
        except Exception:
            return {}

    def _save_source(self, table: str, fmt: str, file: str) -> None:
        import json as _json
        sources = self._load_sources()
        sources[table] = {"format": fmt, "file": file}
        try:
            self._sources_path().write_text(_json.dumps(sources, indent=1))
        except Exception:
            pass

    def table_columns(self) -> Dict[str, List[str]]:
        return {t: m.get("columns", []) for t, m in self.table_metadata.items()}

    @staticmethod
    def sanitize_identifier(name: str) -> str:
        """
        Normalizes column and table headers into valid snake_case SQL identifiers.
        Example: 'Order Date (2025)' -> 'order_date_2025'
        """
        name = name.strip()
        # Remove parenthetical contents or special symbols
        name = re.sub(r'[\(\)\[\]\{\}\?,:;\'"\$%\^&*#@!~`|\/\\]', '', name)
        # Replace spaces, hyphens and dots with underscores
        name = re.sub(r'[\s\.\-]+', '_', name)
        # Clean double underscores and strip edge underscores
        name = re.sub(r'_+', '_', name).strip('_').lower()
        if not name or name[0].isdigit():
            name = f"col_{name}"
        return name

    @staticmethod
    def infer_and_cast_series(series: pd.Series) -> pd.Series:
        """
        Parses date, currency, and numeric representations into native types.
        """
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            # Check for currency symbols or commas
            sample_str = series.dropna().astype(str).head(20)
            is_currency = sample_str.str.contains(r'^\s*[\$€£₹]\s*[\d,]+(\.\d+)?\s*$', regex=True).mean() > 0.6
            if is_currency:
                cleaned = series.astype(str).str.replace(r'[\$,€£₹\s]', '', regex=True)
                converted = pd.to_numeric(cleaned, errors='coerce')
                if converted.notna().mean() > 0.8:
                    return converted

            # Check for numeric strings with commas
            is_numeric_comma = sample_str.str.contains(r'^\s*[\d,]+(\.\d+)?\s*$', regex=True).mean() > 0.8
            if is_numeric_comma:
                cleaned = series.astype(str).str.replace(',', '', regex=False)
                converted = pd.to_numeric(cleaned, errors='coerce')
                if converted.notna().mean() > 0.8:
                    return converted

            # Attempt date parsing if sample looks like dates
            is_date_like = sample_str.str.contains(r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}', regex=True).mean() > 0.6
            if is_date_like:
                try:
                    converted_dates = pd.to_datetime(series, errors='coerce')
                    if converted_dates.notna().mean() > 0.8:
                        return converted_dates.dt.strftime('%Y-%m-%d')
                except Exception:
                    pass

        return series

    def ingest_csv(self, file_path: Path, table_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Reads CSV, normalizes schema, infers data types, and loads into SQLite.
        """
        raw_name = table_name or file_path.stem
        sanitized_table = self.sanitize_identifier(raw_name)

        df = pd.read_csv(file_path, low_memory=False)
        df, cleaning_report = self._prepare_frame(df)

        # Write to SQLite
        with sqlite3.connect(self.db_path) as conn:
            conn.text_factory = _decode_text
            df.to_sql(sanitized_table, conn, if_exists="replace", index=False)

        metadata = self._profile_dataframe(df, sanitized_table, str(file_path))
        metadata["cleaning_report"] = cleaning_report
        self.table_metadata[sanitized_table] = metadata
        self._infer_cross_table_joins()
        return metadata

    def _prepare_frame(self, df: pd.DataFrame, drop_duplicates: bool = True) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """
        Shared by CSV and JSON ingestion: sanitised unique column names, messy-data cleaning and
        type inference. Returns (frame, cleaning_report).
        """
        # Sanitize column names
        cleaned_columns = [self.sanitize_identifier(str(c)) for c in df.columns]
        # Handle duplicates if any
        seen: Dict[str, int] = {}
        unique_columns: List[str] = []
        for col in cleaned_columns:
            if col in seen:
                seen[col] += 1
                unique_columns.append(f"{col}_{seen[col]}")
            else:
                seen[col] = 0
                unique_columns.append(col)
        df.columns = unique_columns

        # Messy-data cleaning (null markers, whitespace, text numbers, mixed dates, spelling
        # variants, duplicate rows); every change is kept in the table's cleaning report
        cleaning_report: List[Dict[str, Any]] = []
        if os.getenv("DATA_CLEANING", "true").lower() == "true":
            from .data_cleaning import clean_dataframe
            df, cleaning_report = clean_dataframe(df, drop_duplicates=drop_duplicates)

        # Type inference and cleaning
        for col in df.columns:
            df[col] = self.infer_and_cast_series(df[col])
        return df, cleaning_report

    def ingest_json(self, file_path: Path, table_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Reads a JSON or JSON Lines file (any size the machine can hold), flattens nested objects
        into columns and turns nested lists of objects into linked child tables. Each table is
        written with its primary key and foreign keys declared in SQLite, so joins are known to
        the model and survive a restart. Returns the metadata of every table created.
        """
        from .json_ingest import json_to_tables
        base = self.sanitize_identifier(table_name or file_path.stem)
        # Existing tables from other files must not be overwritten by a collection of the same name
        sources = self._load_sources()
        taken = {t for t in self.table_metadata
                 if Path(sources.get(t, {}).get("file", "")).name != Path(file_path).name}
        specs, fmt = json_to_tables(file_path, base, taken)
        created = []
        for spec in specs:
            name = self.sanitize_identifier(spec.name)
            # Child rows may legitimately repeat (two identical items in one order), so keep duplicates
            df, report = self._prepare_frame(spec.frame, drop_duplicates=False)
            pk = self.sanitize_identifier(spec.primary_key) if spec.primary_key else None
            fks = [{"column": self.sanitize_identifier(f["column"]), "ref_table": self.sanitize_identifier(f["ref_table"]),
                    "ref_column": self.sanitize_identifier(f["ref_column"])} for f in spec.foreign_keys]
            self._write_with_keys(df, name, pk, fks)
            meta = self.refresh_table_metadata(name)
            if meta is None:
                continue
            meta["original_file"] = str(file_path)
            meta["source_format"] = "JSON Lines" if fmt == "jsonl" else "JSON"
            meta["cleaning_report"] = report
            self._save_source(name, meta["source_format"], str(file_path))
            created.append(meta)
        self._infer_cross_table_joins()
        return created

    def _write_with_keys(self, df: pd.DataFrame, table: str, primary_key: Optional[str],
                         foreign_keys: List[Dict[str, str]]) -> None:
        def q(name: str) -> str:
            return '"' + str(name).replace('"', '""') + '"'

        def sql_type(series: pd.Series) -> str:
            if pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series):
                return "INTEGER"
            if pd.api.types.is_float_dtype(series):
                return "REAL"
            return "TEXT"

        cols = [f"{q(c)} {sql_type(df[c])}" for c in df.columns]
        if primary_key and primary_key in df.columns and df[primary_key].notna().all() and df[primary_key].is_unique:
            cols.append(f"PRIMARY KEY ({q(primary_key)})")
        for fk in foreign_keys:
            if fk["column"] in df.columns:
                cols.append(f"FOREIGN KEY ({q(fk['column'])}) REFERENCES {q(fk['ref_table'])} ({q(fk['ref_column'])})")
        with sqlite3.connect(self.db_path) as conn:
            conn.text_factory = _decode_text
            conn.execute(f"DROP TABLE IF EXISTS {q(table)}")
            conn.execute(f"CREATE TABLE {q(table)} ({', '.join(cols)})")
            df.to_sql(table, conn, if_exists="append", index=False, chunksize=5000)
            conn.commit()

    @staticmethod
    def _profile_dataframe_raw(df: pd.DataFrame, table_name: str, original_file: str) -> Dict[str, Any]:
        """
        Builds table metadata: column types, distinct values, numeric ranges and samples.
        """
        col_types: Dict[str, str] = {}
        for col in df.columns:
            dtype = str(df[col].dtype).lower()
            if 'int' in dtype:
                col_types[col] = "INTEGER"
            elif 'float' in dtype or 'double' in dtype:
                col_types[col] = "REAL"
            else:
                col_types[col] = "TEXT"

        possible_values: Dict[str, List[Any]] = {}
        column_stats: Dict[str, Dict[str, Any]] = {}
        for col in df.columns:
            non_null = df[col].dropna()
            uniques = non_null.unique()
            if len(uniques) <= 30:
                try:
                    vals = sorted(uniques.tolist(), key=lambda x: str(x))
                except Exception:
                    vals = uniques.tolist()
            else:
                vals = list(uniques[:20])
            possible_values[col] = [v.item() if hasattr(v, "item") else v for v in vals]

            stats: Dict[str, Any] = {
                "distinct": int(len(uniques)),
                "nulls": int(len(df) - len(non_null)),
            }
            if col_types[col] in ["INTEGER", "REAL"] and len(non_null):
                mn, mx = non_null.min(), non_null.max()
                stats["min"] = mn.item() if hasattr(mn, "item") else mn
                stats["max"] = mx.item() if hasattr(mx, "item") else mx
            column_stats[col] = stats

        return {
            "table_name": table_name,
            "original_file": original_file,
            "columns": list(df.columns),
            "column_types": col_types,
            "row_count": len(df),
            "sample_rows": df.head(3).to_dict(orient="records"),
            "unique_ratios": {col: float(df[col].nunique() / max(len(df), 1)) for col in df.columns},
            "possible_values": possible_values,
            "column_stats": column_stats
        }

    @classmethod
    def _profile_dataframe(cls, df: pd.DataFrame, table_name: str, original_file: str) -> Dict[str, Any]:
        """Table metadata with NaN / infinity replaced by None, so it is valid JSON for the API."""
        return _json_safe(cls._profile_dataframe_raw(df, table_name, original_file))

    def load_existing_tables(self) -> List[str]:
        """
        Rebuilds in-memory metadata for tables already persisted in the SQLite file,
        so a server restart does not hide tables that still exist on disk.
        """
        if not self.db_path.exists():
            return []
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.text_factory = _decode_text
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
        except Exception:
            return []
        loaded = []
        for (name,) in rows:
            if self.refresh_table_metadata(name):
                loaded.append(name)
        return loaded

    def get_column_possible_values(
        self,
        tables: Optional[List[str]] = None,
        max_values_per_col: int = 25
    ) -> Dict[str, Dict[str, List[Any]]]:
        """
        Retrieves distinct possible values for each column of target tables directly from SQLite
        with fallback to ingested metadata.
        """
        result: Dict[str, Dict[str, List[Any]]] = {}
        target_tables = tables or list(self.table_metadata.keys())

        if not self.db_path.exists():
            for t in target_tables:
                meta = self.table_metadata.get(t, {})
                result[t] = meta.get("possible_values", {})
            return result

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.text_factory = _decode_text
                cursor = conn.cursor()
                for tbl in target_tables:
                    meta = self.table_metadata.get(tbl, {})
                    columns = meta.get("columns", [])
                    if not columns:
                        cursor.execute(f"PRAGMA table_info(\"{tbl}\");")
                        columns = [row[1] for row in cursor.fetchall()]

                    tbl_vals: Dict[str, List[Any]] = {}
                    for col in columns:
                        if self.column_locks.is_locked(tbl, col):
                            tbl_vals[col] = []  # private: values are never exposed
                            continue
                        try:
                            cursor.execute(
                                f"SELECT DISTINCT \"{col}\" FROM \"{tbl}\" WHERE \"{col}\" IS NOT NULL LIMIT {max_values_per_col};"
                            )
                            rows = cursor.fetchall()
                            clean_vals = []
                            for r in rows:
                                val = r[0]
                                if hasattr(val, "item"):
                                    clean_vals.append(val.item())
                                else:
                                    clean_vals.append(val)
                            tbl_vals[col] = clean_vals
                        except Exception:
                            tbl_vals[col] = meta.get("possible_values", {}).get(col, [])
                    result[tbl] = tbl_vals
        except Exception as e:
            for t in target_tables:
                meta = self.table_metadata.get(t, {})
                result[t] = meta.get("possible_values", {})

        return result

    def refresh_table_metadata(self, table_name: str) -> Optional[Dict[str, Any]]:
        """
        Reloads columns, types, row counts, and sample values directly from SQLite
        after a DDL or DML mutation (such as ALTER TABLE DROP COLUMN or DELETE).
        """
        if not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.text_factory = _decode_text
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
                if not cursor.fetchone():
                    self.table_metadata.pop(table_name, None)
                    self._infer_cross_table_joins()
                    return None

                df = pd.read_sql_query(f"SELECT * FROM \"{table_name}\"", conn)
                primary_key, foreign_keys = self._declared_keys(conn, table_name)

            existing = self.table_metadata.get(table_name, {})
            metadata = self._profile_dataframe(df, table_name, existing.get("original_file", f"{table_name}.csv"))
            metadata["primary_key"] = primary_key
            metadata["foreign_keys"] = foreign_keys
            source = existing.get("source_format") and {"format": existing["source_format"], "file": existing.get("original_file")} \
                or self._load_sources().get(table_name)
            if source:
                metadata["source_format"] = source["format"]
                metadata["original_file"] = source.get("file") or metadata.get("original_file")
            self.table_metadata[table_name] = metadata
            self._infer_cross_table_joins()
            return metadata
        except Exception:
            return None

    @staticmethod
    def _declared_keys(conn: sqlite3.Connection, table_name: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Primary and foreign keys declared in the SQLite schema (a database built from CSV
        files has none; an imported SQLite database usually does). Foreign keys that omit the
        referenced column point at the referenced table's primary key.
        """
        try:
            info = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            pk = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]]
            fks = []
            for r in conn.execute(f'PRAGMA foreign_key_list("{table_name}")').fetchall():
                ref_table, from_col, to_col = r[2], r[3], r[4]
                if to_col is None:
                    ref_info = conn.execute(f'PRAGMA table_info("{ref_table}")').fetchall()
                    ref_pk = [x[1] for x in ref_info if x[5]]
                    to_col = ref_pk[0] if len(ref_pk) == 1 else None
                if from_col and to_col:
                    fks.append({"column": from_col, "ref_table": ref_table, "ref_column": to_col})
            return pk, fks
        except Exception:
            return [], []

    @staticmethod
    def entity_base(table_name: str) -> str:
        """
        'employees_cleaned_v2' -> 'employee', 'sales' -> 'sale'.
        """
        base = re.sub(r'(_cleaned|_clean|_final|_data|_v\d+|\d+)+$', '', table_name.lower()).strip('_')
        if base.endswith('ies'):
            return base[:-3] + 'y'
        return base[:-1] if base.endswith('s') else base

    def _infer_cross_table_joins(self) -> None:
        """
        Infers foreign-key candidate links across shared column names and ID conventions.
        A shared key whose name matches one table's entity (manager_id <-> managers) or that is
        unique in one table is a primary relationship; other shared keys are secondary.
        """
        joins = []
        tables = list(self.table_metadata.keys())
        for i in range(len(tables)):
            for j in range(i + 1, len(tables)):
                t1, t2 = tables[i], tables[j]
                cols1 = set(self.table_metadata[t1]["columns"])
                cols2 = set(self.table_metadata[t2]["columns"])
                shared = cols1.intersection(cols2)
                for col in sorted(shared):
                    if not (col.endswith("_id") or col == "id" or "code" in col):
                        continue
                    names_entity = col in (f"{self.entity_base(t1)}_id", f"{self.entity_base(t2)}_id")
                    unique_in = [
                        t for t in (t1, t2)
                        if self.table_metadata[t].get("unique_ratios", {}).get(col, 0) >= 0.999
                    ]
                    primary = names_entity or bool(unique_in)
                    joins.append({
                        "table_1": t1,
                        "column_1": col,
                        "table_2": t2,
                        "column_2": col,
                        "confidence": 0.95 if primary else 0.6,
                        "kind": "primary" if primary else "secondary",
                        "unique_in": unique_in
                    })
        # Declared foreign keys are certain; they replace any inferred join on the same columns
        by_lower = {t.lower(): t for t in tables}
        declared = []
        for t in tables:
            cols_lower = {c.lower(): c for c in self.table_metadata[t]["columns"]}
            for fk in self.table_metadata[t].get("foreign_keys", []):
                ref = by_lower.get(str(fk["ref_table"]).lower())
                if not ref or ref == t and fk["column"] == fk["ref_column"]:
                    continue
                ref_cols = {c.lower(): c for c in self.table_metadata[ref]["columns"]}
                c1 = cols_lower.get(str(fk["column"]).lower())
                c2 = ref_cols.get(str(fk["ref_column"]).lower())
                if c1 and c2:
                    declared.append({"table_1": t, "column_1": c1, "table_2": ref, "column_2": c2,
                                     "confidence": 1.0, "kind": "declared", "unique_in": [ref]})
        if declared:
            keys = {frozenset([(j["table_1"], j["column_1"]), (j["table_2"], j["column_2"])]) for j in declared}
            joins = declared + [j for j in joins if frozenset([(j["table_1"], j["column_1"]), (j["table_2"], j["column_2"])]) not in keys]
        self.inferred_joins = joins

    def get_all_tables(self) -> List[Dict[str, Any]]:
        return list(self.table_metadata.values())

    def clear_all_tables(self) -> None:
        """
        Drops all user tables from SQLite and clears in-memory metadata.
        """
        if self.db_path.exists():
            with sqlite3.connect(self.db_path) as conn:
                conn.text_factory = _decode_text
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
                tables = [r[0] for r in cursor.fetchall()]
                for t in tables:
                    cursor.execute(f"DROP TABLE IF EXISTS \"{t}\";")
                conn.commit()
        self.table_metadata.clear()
        self.inferred_joins.clear()
        self.column_locks.clear()
        try:
            self._sources_path().unlink()
        except Exception:
            pass

class MetadataSchemaLinker:
    """
    Module 1 - Stage 2 & 3:
    Regex & Fuzzy Lexical Schema Filtering and Foreign-Key Join Closure.
    """
    def __init__(self, ingestor: CSVSchemaIngestor, gamma: float = 0.20, top_k: int = 15):
        self.ingestor = ingestor
        self.gamma = gamma
        self.top_k = top_k

    def filter_schema(
        self,
        query: str,
        active_tables: Optional[List[str]] = None
    ) -> Tuple[List[str], Dict[str, List[str]], str]:
        """
        Calculates lexical match score S_lex, applies conversational boost gamma,
        and constructs compact DDL prompt S_pruned.
        """
        active_tables = active_tables or []
        tokens = set(re.findall(r'\b[a-zA-Z0-9_]+\b', query.lower()))
        table_scores: Dict[str, float] = {}
        selected_columns: Dict[str, List[str]] = {}

        for table, meta in self.ingestor.table_metadata.items():
            t_score = 0.0
            # Table name match
            if table.lower() in tokens or any(fuzz.partial_ratio(table.lower(), tok) > 85 for tok in tokens):
                t_score += 1.0

            # Conversational table boost gamma
            if table in active_tables:
                t_score += self.gamma

            matched_cols = []
            for col in meta["columns"]:
                c_score = 0.0
                if col.lower() in tokens:
                    c_score += 1.0
                else:
                    # Token overlap & fuzzy ratio
                    for tok in tokens:
                        if len(tok) > 2 and tok in col.lower():
                            c_score = max(c_score, 0.75)
                        ratio = fuzz.ratio(col.lower(), tok) / 100.0
                        if ratio > 0.8:
                            c_score = max(c_score, ratio)

                if c_score > 0.5:
                    matched_cols.append(col)
                    t_score += c_score * 0.5

            # The LLM always sees every column: pruning to lexically matched columns hid
            # names, join keys and filter columns the question implied but did not spell out.
            selected_columns[table] = meta["columns"]
            table_scores[table] = t_score

        sorted_tables = [t[0] for t in sorted(table_scores.items(), key=lambda x: x[1], reverse=True)]
        if len(sorted_tables) <= self.top_k:
            chosen_tables = sorted_tables
        else:
            chosen_tables = [t for t in sorted_tables if table_scores[t] > 0][:self.top_k] or sorted_tables[:self.top_k]
            # Include joined tables if active query spans relations
            for join in self.ingestor.inferred_joins:
                if join["table_1"] in chosen_tables and join["table_2"] not in chosen_tables:
                    chosen_tables.append(join["table_2"])
                elif join["table_2"] in chosen_tables and join["table_1"] not in chosen_tables:
                    chosen_tables.append(join["table_1"])

        chosen_tables = list(dict.fromkeys(chosen_tables))
        compact_ddl = self.serialize_compact_ddl(chosen_tables, selected_columns)
        return chosen_tables, selected_columns, compact_ddl

    def table_metadata_keys(self) -> List[str]:
        return list(self.ingestor.table_metadata.keys())

    @staticmethod
    def _quote_ident(name: str) -> str:
        """Column names with spaces or symbols must be written in double quotes in SQL."""
        return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else '"' + name.replace('"', '""') + '"'

    @staticmethod
    def _fmt_value(v: Any) -> str:
        if isinstance(v, str):
            return "'" + v.replace("'", "''") + "'"
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v)

    def describe_column(self, meta: Dict[str, Any], col: str, max_values: int = 25) -> str:
        """
        One-line profile of a column for the prompt: full value list for categorical
        columns, range for numeric columns, a few examples for free text / identifiers.
        """
        ctype = meta["column_types"].get(col, "TEXT")
        stats = meta.get("column_stats", {}).get(col, {})
        vals = meta.get("possible_values", {}).get(col, [])
        distinct = stats.get("distinct", len(vals))
        row_count = meta.get("row_count", 0)
        notes = []
        if ctype in ["INTEGER", "REAL"] and "min" in stats:
            if distinct <= 12 and distinct < row_count:
                notes.append("values: " + ", ".join(self._fmt_value(v) for v in vals))
            else:
                notes.append(f"range {self._fmt_value(stats['min'])} to {self._fmt_value(stats['max'])}")
        elif vals:
            is_unique = row_count > 0 and distinct >= row_count
            is_identifier = col.endswith("_id") or col == "id"
            if distinct <= max_values and not (is_unique and is_identifier):
                notes.append("values: " + ", ".join(self._fmt_value(v) for v in vals[:max_values]))
            else:
                examples = ", ".join(self._fmt_value(v) for v in vals[:3])
                notes.append(f"e.g. {examples} ({distinct} distinct{', unique' if is_unique else ''})")
        if stats.get("nulls"):
            notes.append(f"{stats['nulls']} NULL")
        return "; ".join(notes)

    def serialize_compact_ddl(
        self,
        tables: List[str],
        selected_columns: Optional[Dict[str, List[str]]] = None
    ) -> str:
        """
        Serializes CREATE TABLE DDL with every column annotated with its type and a value
        profile, followed by sample rows and the inferred join keys.
        """
        lines = []
        for table in tables:
            meta = self.ingestor.table_metadata.get(table)
            if not meta:
                continue
            cols = selected_columns.get(table, meta["columns"]) if selected_columns else meta["columns"]
            lines.append(f"CREATE TABLE {table} (  -- {meta.get('row_count', '?')} rows")
            for idx, col in enumerate(cols):
                ctype = meta["column_types"].get(col, "TEXT")
                sep = "," if idx < len(cols) - 1 else ""
                locked = self.ingestor.column_locks.is_locked(table, col)
                note = ("LOCKED private column: its values are hidden and any query that uses it is refused"
                        if locked else self.describe_column(meta, col))
                pk = " PRIMARY KEY" if meta.get("primary_key") == [col] else ""
                lines.append(f"  {self._quote_ident(col)} {ctype}{pk}{sep}" + (f"  -- {note}" if note else ""))
            if len(meta.get("primary_key") or []) > 1:
                lines.append(f"  -- primary key ({', '.join(meta['primary_key'])})")
            lines.append(");")

            samples = meta.get("sample_rows", [])[:2]
            if samples:
                lines.append(f"-- Sample rows ({', '.join(cols)}):")
                for s in samples:
                    lines.append("--   (" + ", ".join(
                        "<locked>" if self.ingestor.column_locks.is_locked(table, k) else self._fmt_value(s.get(k))
                        for k in cols) + ")")
            lines.append("")

        rels = [j for j in self.ingestor.inferred_joins if j["table_1"] in tables and j["table_2"] in tables]
        if rels:
            lines.append("-- Join keys (use these to link tables; foreign keys first):")
            order = {"declared": 0, "primary": 1}
            for j in sorted(rels, key=lambda r: order.get(r.get("kind"), 2)):
                label = {"declared": "foreign key", "primary": "primary"}.get(j.get("kind", "primary"), "secondary, shared attribute")
                lines.append(f"--   {j['table_1']}.{j['column_1']} = {j['table_2']}.{j['column_2']}  ({label})")

        return "\n".join(lines).strip()

    def format_column_possible_values(
        self,
        possible_values: Dict[str, Dict[str, List[Any]]],
        selected_columns: Optional[Dict[str, List[str]]] = None
    ) -> str:
        """
        Formats the possible column values into a clear, clean representation for the LLM.
        Provides distinct categories/values for columns so the LLM does not hallucinate
        column values or filter values in SQL.
        """
        lines = []
        for tbl, cols in possible_values.items():
            lines.append(f"Table '{tbl}':")
            target_cols = selected_columns.get(tbl, list(cols.keys())) if selected_columns else list(cols.keys())
            for col in target_cols:
                vals = cols.get(col, [])
                if vals:
                    # Provide up to 25 representative distinct values
                    disp = vals[:25]
                    lines.append(f"  - {col}: {disp}")
                else:
                    lines.append(f"  - {col}: []")
            lines.append("")
        return "\n".join(lines).strip()

