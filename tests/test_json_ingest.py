"""
JSON / JSON Lines ingestion tests.
Run: python3 -m unittest tests.test_json_ingest
Zero emojis used in this file.
"""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.module1_ingestion import CSVSchemaIngestor  # noqa: E402

SAMPLE = ROOT / "samples" / "orders.json"


class JsonIngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ing = CSVSchemaIngestor(self.tmp / "t.db")

    def rows(self, sql):
        with sqlite3.connect(self.tmp / "t.db") as c:
            return c.execute(sql).fetchall()

    def write(self, name, obj, lines=False):
        p = self.tmp / name
        p.write_text("\n".join(json.dumps(o) for o in obj) if lines else json.dumps(obj))
        return p

    def test_nested_sample_becomes_linked_tables(self):
        metas = {m["table_name"]: m for m in self.ing.ingest_json(SAMPLE)}
        self.assertEqual(set(metas), {"orders_info", "orders", "orders_items"})
        self.assertEqual(metas["orders_info"]["row_count"], 1)  # top-level single values are kept
        self.assertEqual(metas["orders"]["row_count"], 250)
        self.assertIn("customer_address_city", metas["orders"]["columns"])  # nested object flattened
        self.assertEqual(metas["orders"]["primary_key"], ["order_id"])
        fk = metas["orders_items"]["foreign_keys"][0]
        self.assertEqual((fk["column"], fk["ref_table"], fk["ref_column"]), ("order_id", "orders", "order_id"))
        kinds = {(j["table_1"], j["table_2"]): j["kind"] for j in self.ing.inferred_joins}
        self.assertEqual(kinds.get(("orders_items", "orders")), "declared")
        # Child rows add up to the parent totals: nothing lost or duplicated
        self.assertEqual(self.rows("SELECT SUM(quantity * unit_price) FROM orders_items")[0][0],
                         self.rows("SELECT SUM(total_amount) FROM orders")[0][0])

    def test_value_lists_and_booleans(self):
        self.ing.ingest_json(SAMPLE)
        tags = [r[0] for r in self.rows("SELECT tags FROM orders WHERE tags IS NOT NULL")]
        self.assertTrue(any(", " in t for t in tags))
        self.assertEqual({r[0] for r in self.rows("SELECT DISTINCT payment_paid FROM orders")}, {0, 1})

    def test_json_lines_and_wrapper_shapes(self):
        p = self.write("events.jsonl", [{"id": i, "user": {"name": f"u{i}"}, "clicks": [{"page": "a"}, {"page": "b"}]}
                                        for i in range(1, 4)], lines=True)
        metas = {m["table_name"]: m for m in self.ing.ingest_json(p)}
        self.assertEqual(metas["events"]["source_format"], "JSON Lines")
        self.assertEqual(metas["events_clicks"]["row_count"], 6)
        self.assertEqual(metas["events_clicks"]["foreign_keys"][0]["ref_column"], "id")
        p = self.write("keyed.json", {"u1": {"name": "A"}, "u2": {"name": "B"}})
        self.assertEqual(self.ing.ingest_json(p)[0]["row_count"], 2)
        p = self.write("single.json", {"name": "only", "size": 3})
        self.assertEqual(self.ing.ingest_json(p)[0]["row_count"], 1)

    def test_one_file_with_many_kinds_of_data(self):
        metas = {m["table_name"]: m for m in self.ing.ingest_json(ROOT / "tests" / "eval" / "datasets" / "json" / "sample_mixed.json")}
        self.assertEqual(set(metas), {"sample_mixed_info", "departments", "employees", "products", "orders",
                                      "orders_items", "activity_log_login", "activity_log_payment",
                                      "activity_log_support_ticket", "office_locations"})
        self.assertEqual(metas["sample_mixed_info"]["row_count"], 1)          # single values and settings
        self.assertIn("product_id", metas["products"]["columns"])           # records keyed by id
        self.assertEqual(metas["office_locations"]["row_count"], 5)         # list of plain values
        self.assertEqual(self.rows("SELECT budget FROM departments ORDER BY dept_id"), [(4500000,), (2800000,), (1200000,)])
        self.assertEqual(self.rows("SELECT joined FROM employees WHERE emp_id = 'E102'"), [("2020-09-15",)])
        joins = {(j["table_1"], j["table_2"]) for j in self.ing.inferred_joins} | {(j["table_2"], j["table_1"]) for j in self.ing.inferred_joins}
        self.assertIn(("orders_items", "products"), joins)
        self.assertIn(("employees", "departments"), joins)

    def test_json_never_overwrites_tables_from_other_files(self):
        p = self.write("first.json", {"employees": [{"emp_id": "A", "name": "x"}, {"emp_id": "B", "name": "y"}]})
        self.ing.ingest_json(p)
        names = {m["table_name"] for m in self.ing.ingest_json(ROOT / "tests" / "eval" / "datasets" / "json" / "sample_mixed.json")}
        self.assertIn("sample_mixed_employees", names)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM employees")[0][0], 2)

    def test_repeated_child_rows_are_kept(self):
        p = self.write("o.json", [{"id": 1, "items": [{"sku": "x"}, {"sku": "x"}]}])
        self.ing.ingest_json(p)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM o_items")[0][0], 2)

    def test_invalid_file_gives_clear_error(self):
        p = self.tmp / "bad.json"
        p.write_text('{"a": 1,,}')
        with self.assertRaises(ValueError):
            self.ing.ingest_json(p)

    def test_source_format_survives_restart(self):
        self.ing.ingest_json(SAMPLE)
        again = CSVSchemaIngestor(self.tmp / "t.db")
        again.load_existing_tables()
        self.assertEqual(again.table_metadata["orders"]["source_format"], "JSON")
        self.assertEqual(again.table_metadata["orders_items"]["foreign_keys"][0]["ref_table"], "orders")

    def test_questions_work_on_json_tables(self):
        from tests.eval.harness import EvalEnv
        env = EvalEnv("library", engine="offline")
        try:
            env.ingestor.ingest_json(SAMPLE)
            sql = ("SELECT o.customer_name, SUM(i.quantity) AS units FROM orders o JOIN orders_items i "
                   "ON i.order_id = o.order_id GROUP BY o.customer_name ORDER BY units DESC LIMIT 1")
            env.scripted = lambda q: sql
            r = env.ask("s", "Which customer bought the most units?")
            self.assertEqual(r.outcome, "done")
            self.assertEqual(r.rows[0][0], self.expected_top())
        finally:
            env.close()

    def expected_top(self):
        data = json.loads(SAMPLE.read_text())["orders"]
        units = {}
        for o in data:
            units[o["customer"]["name"]] = units.get(o["customer"]["name"], 0) + sum(i["quantity"] for i in o["items"])
        return max(units, key=units.get)


if __name__ == "__main__":
    unittest.main()
