"""
Column-lock tests. They drive the real AgentOrchestrator with a scripted SQL generator, so the
results do not depend on a language model.
Run: python3 -m unittest tests.test_column_locks
Zero emojis used in this file.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from tests.eval.harness import EvalEnv  # noqa: E402
from app.column_locks import ColumnLockRegistry  # noqa: E402

EMP = "employees_cleaned_v2"
MGR = "managers_cleaned_v2"


class ColumnLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = EvalEnv("org_v2", engine="offline")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def setUp(self):
        self.env.reset()
        self.env.ingestor.column_locks.clear()
        self.env.ingestor.column_locks.set_lock(EMP, "salary", True)
        self.sql = {}
        self.env.scripted = lambda q: self.sql.get(q)

    def ask(self, q, sql):
        self.sql[q] = sql
        return self.env.ask("s1", q)

    def test_reading_locked_column_is_refused(self):
        r = self.ask("What is the salary of each employee?", f"SELECT employee_name, salary FROM {EMP}")
        self.assertEqual(r.outcome, "blocked")
        self.assertIn("salary", r.block_reason)
        self.assertIn("locked", r.block_reason.lower())

    def test_filter_aggregate_and_sort_on_locked_column_are_refused(self):
        cases = [
            ("Who earns more than 70000?", f"SELECT employee_name FROM {EMP} WHERE salary > 70000"),
            ("What is the average salary?", f"SELECT AVG(salary) FROM {EMP}"),
            ("Who is paid the most?", f"SELECT employee_name FROM {EMP} ORDER BY salary DESC LIMIT 1"),
            ("Employees above the average pay", f"SELECT employee_name FROM {EMP} WHERE employee_id IN "
                                                f"(SELECT employee_id FROM {EMP} WHERE salary > 60000)"),
        ]
        for q, sql in cases:
            with self.subTest(q=q):
                self.assertEqual(self.ask(q, sql).outcome, "blocked")

    def test_select_star_hides_locked_column(self):
        r = self.ask("Show all employees", f"SELECT * FROM {EMP}")
        self.assertEqual(r.outcome, "done")
        self.assertNotIn("salary", [c.lower() for c in r.columns])
        self.assertIn("employee_name", r.columns)
        self.assertEqual(len(r.rows), 12)

    def test_same_column_name_in_unlocked_table_is_allowed(self):
        r = self.ask("What do managers earn?", f"SELECT manager_name, salary FROM {MGR}")
        self.assertEqual(r.outcome, "done")
        self.assertIn("salary", r.columns)

    def test_queries_without_locked_column_still_work(self):
        r = self.ask("How many employees are there?", f"SELECT COUNT(*) AS n FROM {EMP}")
        self.assertEqual(r.outcome, "done")
        self.assertEqual(r.rows[0][0], 12)

    def test_writing_locked_column_is_refused_and_data_unchanged(self):
        before = self.env.dump()
        r = self.ask("Give everyone in D01 a 10% raise",
                     f"UPDATE {EMP} SET salary = salary * 1.1 WHERE department_id = 'D01'")
        self.assertEqual(r.outcome, "blocked")
        self.assertEqual(self.env.dump(), before)

    def test_dropping_locked_column_is_refused(self):
        r = self.ask("Remove the salary column", f"ALTER TABLE {EMP} DROP COLUMN salary")
        self.assertEqual(r.outcome, "blocked")

    def test_custom_sql_is_checked_too(self):
        r = self.env.ask("s1", "", custom_sql=f"SELECT employee_name, salary FROM {EMP}")
        self.assertEqual(r.outcome, "blocked")

    def test_locked_values_are_not_sent_to_the_model(self):
        _, _, ddl = self.env.linker.filter_schema("employee salary", [])
        emp_block = ddl.split(f"CREATE TABLE {EMP}")[1].split("CREATE TABLE")[0]
        self.assertIn("LOCKED", emp_block)
        self.assertNotIn("75000", emp_block)
        values = self.env.ingestor.get_column_possible_values([EMP])
        self.assertEqual(values[EMP]["salary"], [])

    def test_unlock_restores_access(self):
        self.env.ingestor.column_locks.set_lock(EMP, "salary", False)
        r = self.ask("What is the average salary?", f"SELECT AVG(salary) FROM {EMP}")
        self.assertEqual(r.outcome, "done")

    def test_locks_persist_across_restart(self):
        reloaded = ColumnLockRegistry(self.env.ingestor.column_locks.path)
        self.assertTrue(reloaded.is_locked(EMP, "salary"))
        self.assertFalse(reloaded.is_locked(MGR, "salary"))

    def test_question_needing_locked_column_errors_even_if_sql_avoids_it(self):
        # The model "answers" without the column; the question still needs it, so it must error
        for q in ["What is Pooja's salary?", "Who earns more than 70000?", "Show the salry of Pooja"]:
            with self.subTest(q=q):
                r = self.ask(q, f"SELECT employee_name FROM {EMP} WHERE employee_name = 'Pooja'")
                self.assertEqual(r.outcome, "blocked")
                self.assertIn("locked", r.block_reason.lower())

    def test_system_catalogue_cannot_reveal_schema(self):
        r = self.env.ask("s1", "", custom_sql="SELECT name, sql FROM sqlite_master")
        self.assertEqual(r.outcome, "blocked")

    def test_result_voting_never_runs_locked_queries(self):
        with self.assertRaises(ValueError):
            self.env.orchestrator._result_signature(f"SELECT AVG(salary) FROM {EMP}")


if __name__ == "__main__":
    unittest.main()
