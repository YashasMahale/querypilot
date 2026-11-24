"""
Comprehensive Integration & Unit Test Suite for QueryPilot.
Tests all 6 modules, sandboxing, error repair, security, and API endpoints.
Zero emojis used throughout this file.
"""

import os
import sys
import unittest
from pathlib import Path

# Add project root and backend to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))

import pandas as pd
from app.config import settings
from app.module1_ingestion import CSVSchemaIngestor, MetadataSchemaLinker
from app.module2_cop_parser import CoPSQLParser
from app.module3_execution_sandbox import TransactionalExecutionEngine
from app.module4_context_manager import DeepConversationalContextEngine
from app.module5_insight_visualizer import InsightVisualizerEngine
from app.module6_security_guardrails import SecurityVerdict, TransactionalSecurityGuardrails
from fastapi.testclient import TestClient
from app.api import app

class TestQueryPilotSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db_path = ROOT_DIR / "test_querypilot.db"
        cls.data_dir = ROOT_DIR / "data"
        cls.snapshots_dir = ROOT_DIR / "snapshots"
        
        cls.ingestor = CSVSchemaIngestor(db_path=cls.db_path)
        cls.linker = MetadataSchemaLinker(ingestor=cls.ingestor)
        cls.parser = CoPSQLParser(settings=settings)
        cls.executor = TransactionalExecutionEngine(
            db_path=cls.db_path,
            data_dir=cls.data_dir,
            snapshots_dir=cls.snapshots_dir
        )
        cls.context_engine = DeepConversationalContextEngine()
        cls.visualizer = InsightVisualizerEngine()
        cls.guardrails = TransactionalSecurityGuardrails(
            snapshots_dir=cls.snapshots_dir,
            data_dir=cls.data_dir
        )
        cls.client = TestClient(app)

        # Pre-ingest employees table for test cases from samples directory
        cls.emp_csv = ROOT_DIR / "samples" / "employees.csv"
        if not cls.emp_csv.exists():
            cls.emp_csv = cls.data_dir / "employees.csv"
        from app.api import ingestor as api_ingestor
        cls.api_ingestor = api_ingestor
        cls.api_had_employees = "employees" in api_ingestor.table_metadata
        if cls.emp_csv.exists():
            cls.ingestor.ingest_csv(cls.emp_csv)
            api_ingestor.ingest_csv(cls.emp_csv)

    # 1. Module 1 Tests
    def test_module1_csv_ingestion_and_schema_linking(self):
        self.assertTrue(self.emp_csv.exists(), "employees.csv must exist in samples or data directory")
        meta = self.ingestor.ingest_csv(self.emp_csv)
        self.assertEqual(meta["table_name"], "employees")
        self.assertIn("salary", meta["columns"])
        self.assertIn("emp_id", meta["columns"])
        self.assertEqual(meta["column_types"]["salary"], "INTEGER")

        # Verify distinct column possible values extraction
        self.assertIn("possible_values", meta)
        col_vals = self.ingestor.get_column_possible_values(["employees"])
        self.assertIn("employees", col_vals)
        self.assertIn("role", col_vals["employees"])
        self.assertTrue(len(col_vals["employees"]["role"]) > 0)

        # Verify column possible values formatting for LLM prompt
        formatted_vals = self.linker.format_column_possible_values(col_vals)
        self.assertIn("Table 'employees':", formatted_vals)
        self.assertIn("role:", formatted_vals)

        chosen_tables, selected_cols, compact_ddl = self.linker.filter_schema("Show salaries of employees")
        self.assertIn("employees", chosen_tables)
        self.assertIn("CREATE TABLE employees", compact_ddl)
        # Every column reaches the LLM, not only the ones named in the question
        for col in meta["columns"]:
            self.assertIn(f"  {col} ", compact_ddl)
        # Categorical columns carry their exact values; numeric columns their range
        self.assertIn("range", compact_ddl)

    # 2. Module 2 Tests
    def test_module2_cop_classification_and_sql_compilation(self):
        op_dql = self.parser.classify_operation("What is the average salary of employees?")
        self.assertEqual(op_dql, "DQL")
        
        _, cop_plan, sql = self.parser.deterministic_cop_compile(
            "What is the average salary of employees?",
            "",
            self.ingestor.table_metadata,
            ["employees"]
        )
        self.assertIn("AVG(SALARY)", sql.upper())
        self.assertIn("# Step", cop_plan)

        # Test extraction of LLM responses across different formats
        json_resp = '{"op_type": "DQL", "cop_plan": "# plan", "sql_query": "SELECT * FROM employees WHERE department = \'Sales\';"}'
        extracted_json = self.parser.extract_llm_response(json_resp)
        self.assertEqual(extracted_json["sql_query"], "SELECT * FROM employees WHERE department = 'Sales';")
        self.assertEqual(extracted_json["op_type"], "DQL")

        markdown_resp = "Here is the SQL query:\n```sql\nSELECT name, salary FROM employees WHERE salary > 90000;\n```"
        extracted_md = self.parser.extract_llm_response(markdown_resp)
        self.assertIn("SELECT name, salary FROM employees", extracted_md["sql_query"])

        raw_sql_resp = "SELECT emp_id, name FROM employees LIMIT 10;"
        extracted_raw = self.parser.extract_llm_response(raw_sql_resp)
        self.assertIn("SELECT emp_id, name FROM employees", extracted_raw["sql_query"])

        # Test generate with schema, user question, and column values
        col_vals_text = "Table 'employees':\n  - department: ['Engineering', 'Marketing']"
        gen_op, gen_plan, gen_sql, gen_eng = self.parser.generate(
            user_question="Show employees in Engineering",
            ddl_schema="CREATE TABLE employees (emp_id INT, name TEXT, department TEXT);",
            column_values_text=col_vals_text,
            table_meta=self.ingestor.table_metadata,
            active_tables=["employees"]
        )
        self.assertEqual(gen_op, "DQL")
        self.assertIn("SELECT", gen_sql.upper())

        op_dml = self.parser.classify_operation("Increase salary by 10% for employee 101")
        self.assertEqual(op_dml, "DML_SAFE")
        
        _, _, update_sql = self.parser.deterministic_cop_compile(
            "Increase salary by 10% for employee 101",
            "",
            self.ingestor.table_metadata,
            ["employees"],
            inherited_filters=["emp_id = 101"]
        )
        self.assertIn("UPDATE EMPLOYEES", update_sql.upper())
        self.assertIn("RETURNING *", update_sql.upper())

        # Test DELETE with entity ID conditions (e.g. 'delete employee 105')
        op_del = self.parser.classify_operation("delete employee 105")
        self.assertEqual(op_del, "DML_SAFE")
        _, _, del_sql_105 = self.parser.deterministic_cop_compile(
            "delete employee 105",
            "",
            self.ingestor.table_metadata,
            ["employees"]
        )
        self.assertIn("DELETE FROM EMPLOYEES", del_sql_105.upper())
        self.assertIn("WHERE EMP_ID = 105", del_sql_105.upper())
        self.assertIn("RETURNING *", del_sql_105.upper())

        # Test DELETE with 'with id 105'
        _, _, del_sql_id = self.parser.deterministic_cop_compile(
            "delete employee with id 105",
            "",
            self.ingestor.table_metadata,
            ["employees"]
        )
        self.assertIn("WHERE EMP_ID = 105", del_sql_id.upper())

        # Test DELETE with numeric threshold
        _, _, del_sql_salary = self.parser.deterministic_cop_compile(
            "delete employees with salary < 50000",
            "",
            self.ingestor.table_metadata,
            ["employees"]
        )
        self.assertIn("WHERE SALARY < 50000", del_sql_salary.upper())
        self.assertIn("RETURNING *", del_sql_salary.upper())

        # Test LLM bare DELETE auto-repair: prevents deleting all rows
        repaired_sql, rep_op = self.parser._validate_and_repair_sql(
            candidate_sql="DELETE FROM employees;",
            user_question="delete employee 105",
            active_tables=["employees"],
            table_meta=self.ingestor.table_metadata
        )
        self.assertEqual(rep_op, "DML_SAFE")
        self.assertIn("WHERE EMP_ID = 105", repaired_sql.upper())
        self.assertIn("RETURNING *", repaired_sql.upper())

        # Test explicit unscoped wipe classification
        op_bulk = self.parser.classify_operation("delete all rows from employees")
        self.assertEqual(op_bulk, "DML_BULK")

        # Test User Intent Detection for DDL Column Deletion vs DML Row Deletion
        intent_col1 = self.parser.detect_user_intent(
            "delete column department_id",
            table_meta=self.ingestor.table_metadata,
            active_tables=["employees"]
        )
        self.assertEqual(intent_col1["intent"], "DDL_DROP_COLUMN")
        self.assertEqual(intent_col1["op_type"], "DDL")
        self.assertEqual(intent_col1["target_column"], "department_id")

        intent_col2 = self.parser.detect_user_intent(
            "drop the salary column",
            table_meta=self.ingestor.table_metadata,
            active_tables=["employees"]
        )
        self.assertEqual(intent_col2["intent"], "DDL_DROP_COLUMN")
        self.assertEqual(intent_col2["target_column"], "salary")

        intent_col3 = self.parser.detect_user_intent(
            "delete a column",
            table_meta=self.ingestor.table_metadata,
            active_tables=["employees"]
        )
        self.assertEqual(intent_col3["intent"], "DDL_DROP_COLUMN")
        self.assertEqual(intent_col3["op_type"], "DDL")

        intent_row = self.parser.detect_user_intent(
            "delete employee 105",
            table_meta=self.ingestor.table_metadata,
            active_tables=["employees"]
        )
        self.assertEqual(intent_row["intent"], "DML_DELETE_ROWS")
        self.assertEqual(intent_row["op_type"], "DML_SAFE")

        # Verify classify_operation returns DDL for column operations
        self.assertEqual(self.parser.classify_operation("delete column department_id"), "DDL")
        self.assertEqual(self.parser.classify_operation("drop column salary"), "DDL")
        self.assertEqual(self.parser.classify_operation("delete a column"), "DDL")

        # Verify deterministic compiler generates ALTER TABLE DROP COLUMN and NEVER DELETE FROM
        _, _, drop_col_sql = self.parser.deterministic_cop_compile(
            "delete column department_id from employees",
            "",
            self.ingestor.table_metadata,
            ["employees"]
        )
        self.assertIn("ALTER TABLE EMPLOYEES DROP COLUMN DEPARTMENT_ID", drop_col_sql.upper())
        self.assertNotIn("DELETE FROM", drop_col_sql.upper())

        # Verify LLM hallucination repair: if LLM returned DELETE FROM for column deletion request,
        # it is intercepted and repaired to ALTER TABLE DROP COLUMN
        repaired_ddl, rep_ddl_op = self.parser._validate_and_repair_sql(
            candidate_sql="DELETE FROM employees;",
            user_question="delete column department_id",
            active_tables=["employees"],
            table_meta=self.ingestor.table_metadata
        )
        self.assertEqual(rep_ddl_op, "DDL")
        self.assertIn("ALTER TABLE EMPLOYEES DROP COLUMN DEPARTMENT_ID", repaired_ddl.upper())
        self.assertNotIn("DELETE FROM", repaired_ddl.upper())

        # Test Multi-Table Intent Detection & Projection Resolution
        test_multi_meta = {
            "employees": {"columns": ["employee_id", "employee_name", "department_id", "manager_id"], "column_types": {"employee_id": "INTEGER", "employee_name": "TEXT", "department_id": "TEXT", "manager_id": "INTEGER"}},
            "departments_cleaned_v2": {"columns": ["department_id", "department_name", "location"], "column_types": {"department_id": "TEXT", "department_name": "TEXT", "location": "TEXT"}},
            "managers": {"columns": ["manager_id", "manager_name", "department_id"], "column_types": {"manager_id": "INTEGER", "manager_name": "TEXT", "department_id": "TEXT"}}
        }
        multi_q = "Display each employee's name along with their department name and manager name."
        intent_multi = self.parser.detect_user_intent(multi_q, table_meta=test_multi_meta, active_tables=["departments_cleaned_v2", "employees", "managers"])
        self.assertEqual(intent_multi["intent"], "DQL_SELECT")
        self.assertEqual(intent_multi["target_table"], "employees")
        self.assertIn("employees.employee_name", intent_multi["projected_columns"])
        self.assertIn("departments_cleaned_v2.department_name", intent_multi["projected_columns"])
        self.assertIn("managers.manager_name", intent_multi["projected_columns"])

        _, _, multi_sql = self.parser.deterministic_cop_compile(multi_q, "", test_multi_meta, ["departments_cleaned_v2", "employees", "managers"])
        self.assertIn("employees.employee_name", multi_sql)
        self.assertIn("departments_cleaned_v2.department_name", multi_sql)
        self.assertIn("managers.manager_name", multi_sql)
        self.assertNotIn("managers.*", multi_sql)

        # Valid SELECT statements from the LLM are kept as generated (no regex projection rewrite)
        llm_select = "SELECT e.employee_name, d.department_name FROM employees e JOIN departments_cleaned_v2 d ON e.department_id = d.department_id;"
        kept_sql, kept_op = self.parser._validate_and_repair_sql(
            llm_select,
            multi_q,
            active_tables=["departments_cleaned_v2", "employees", "managers"],
            table_meta=test_multi_meta
        )
        self.assertEqual(kept_sql, llm_select)
        self.assertEqual(kept_op, "DQL")

        # Operation type comes from the SQL AST, not from words inside it
        self.assertEqual(self.parser.classify_sql("SELECT * FROM employees WHERE role = 'update lead';"), "DQL")
        self.assertEqual(self.parser.classify_sql("UPDATE employees SET salary = 1 WHERE emp_id = 1;"), "DML_SAFE")
        self.assertEqual(self.parser.classify_sql("DELETE FROM employees;"), "DML_BULK")
        self.assertEqual(self.parser.classify_sql("ALTER TABLE employees DROP COLUMN role;"), "DDL")
        self.assertIsNone(self.parser.classify_sql("delete employee 105"))

        # Mandatory constraint C1: multi-row subqueries need IN / EXISTS, scalar ones may use =
        self.assertTrue(self.parser.check_constraints(
            "employees in Mumbai departments",
            "SELECT * FROM employees WHERE department_id = (SELECT department_id FROM departments WHERE location = 'Mumbai');"))
        self.assertEqual(self.parser.check_constraints(
            "employees in Mumbai departments",
            "SELECT * FROM employees WHERE department_id IN (SELECT department_id FROM departments WHERE location = 'Mumbai');"), [])
        self.assertEqual(self.parser.check_constraints(
            "employees above average", "SELECT * FROM employees WHERE salary > (SELECT AVG(salary) FROM employees);"), [])

        # Mandatory constraint C2: per-group ranks need RANK() OVER (PARTITION BY ...)
        per_group_q = "Find the second highest paid employee in each department"
        self.assertTrue(self.parser.check_constraints(
            per_group_q, "SELECT first_name FROM employees ORDER BY salary DESC LIMIT 1 OFFSET 1;"))
        self.assertEqual(self.parser.check_constraints(
            per_group_q,
            "SELECT first_name FROM (SELECT first_name, RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) AS rnk FROM employees) WHERE rnk = 2;"), [])
        self.assertTrue(self.parser.check_constraints(
            per_group_q,
            "SELECT e.first_name FROM employees e WHERE e.salary = (SELECT MAX(e2.salary) FROM employees e2 WHERE e2.department_id = e.department_id);"))
        self.assertEqual(self.parser.check_constraints(
            "Count employees per department and show the top 3",
            "SELECT department_id, COUNT(*) AS c FROM employees GROUP BY department_id ORDER BY c DESC LIMIT 3;"), [])
        self.assertEqual(self.parser.check_constraints(
            "Find the second highest paid employee", "SELECT first_name FROM employees ORDER BY salary DESC LIMIT 1 OFFSET 1;"), [])

        # Offline compiler: "the employee with the highest salary" is a row lookup, not MAX()
        _, _, top_sql = self.parser.deterministic_cop_compile(
            "Find the employee with the highest salary", "", self.ingestor.table_metadata, ["employees"]
        )
        self.assertIn("ORDER BY SALARY DESC LIMIT 1", top_sql.upper())
        self.assertNotIn("MAX(", top_sql.upper())

        # Verify Security Guardrail requires confirmation for DROP COLUMN
        verdict, reason, _ = self.guardrails.validate_sql_policy("ALTER TABLE employees DROP COLUMN department_id;")
        self.assertEqual(verdict, SecurityVerdict.ALLOW_WITH_CONFIRMATION)
        self.assertIn("DROP COLUMN", reason)

    # 3. Module 3 Tests
    def test_module3_savepoint_sandbox_and_critic_repair(self):
        ok, df_res, err, sp = self.executor.execute_in_savepoint(
            "SELECT * FROM employees LIMIT 3;",
            "DQL",
            attempt=0
        )
        self.assertTrue(ok)
        self.assertIsNotNone(df_res)
        self.assertEqual(len(df_res), 3)

        bad_sql = "SELECT empid_number, salary FROM employees;"
        fail_ok, _, err_msg, _ = self.executor.execute_in_savepoint(bad_sql, "DQL", attempt=0)
        self.assertFalse(fail_ok)
        self.assertIn("no such column", err_msg.lower())

        reflection = self.executor.critic_analyze_error(
            failed_sql=bad_sql,
            error_msg=err_msg,
            table_meta=self.ingestor.table_metadata
        )
        self.assertEqual(reflection["error_type"], "COLUMN_NOT_FOUND")
        self.assertEqual(reflection["suggested_replacement"], "emp_id")
        self.assertIn("emp_id", reflection["repaired_sql"])

    # 4. Module 4 Tests: fixed conversational window and follow-up resolution
    # (the full behavioural suite lives in tests/test_context.py)
    def test_module4_conversational_context_window(self):
        engine = DeepConversationalContextEngine()
        meta = self.ingestor.table_metadata
        session_id = "test_context_session"
        self.assertEqual(engine.w, 100)

        q1 = "Show employees with salary below 100000"
        first = engine.resolve_context(session_id, q1, meta)
        self.assertFalse(first.is_follow_up)
        self.assertEqual(first.scope_filters, [])
        engine.record_turn(session_id, q1, sql_query="SELECT * FROM employees WHERE salary < 100000",
                           op_type="DQL", table_meta=meta)

        follow = engine.resolve_context(session_id, "What is their average performance rating?", meta)
        self.assertTrue(follow.is_follow_up)
        self.assertEqual(follow.kind, "scope")
        self.assertEqual(follow.scope_table, "employees")
        self.assertEqual(follow.scope_filters, ["salary < 100000"])

        # A self-contained question must not inherit the earlier filter
        fresh = engine.resolve_context(session_id, "Show Marketing department employees", meta)
        self.assertFalse(fresh.is_follow_up)
        self.assertEqual(fresh.scope_filters, [])

        # Only the last 100 turns are kept
        for i in range(105):
            engine.record_turn(session_id, f"q{i}", sql_query=f"SELECT * FROM employees WHERE emp_id = {i}",
                               op_type="DQL", table_meta=meta)
        self.assertEqual(len(engine.get_or_create_session(session_id).history), 100)
        self.assertEqual(engine.get_session_summary(session_id)["window_size"], 100)

    # 5. Module 5 Tests
    def test_module5_insight_and_chart_selection(self):
        df_sample = pd.DataFrame({
            "department": ["Engineering", "Finance", "Marketing"],
            "total_spend": [120000, 85000, 45000]
        })
        summary, chart_spec = self.visualizer.generate_read_insights_and_chart(df_sample, "Show spend by department")
        self.assertIsNotNone(chart_spec)
        self.assertEqual(chart_spec["chart_type"], "bar_chart")
        self.assertIn("Engineering", summary)

    # 6. Module 6 Tests
    def test_module6_security_guardrails(self):
        wrapped, tag = self.guardrails.ppa_wrap_prompt("Show employees")
        self.assertIn(tag, wrapped)
        self.assertIn("BEGIN_ENCRYPTED_USER_INPUT_BOUNDARY", wrapped)

        stacked_sql = "SELECT * FROM employees; DROP TABLE employees;"
        verdict, reason, _ = self.guardrails.validate_sql_policy(stacked_sql)
        self.assertEqual(verdict, SecurityVerdict.BLOCK_MALICIOUS)

        unscoped_del = "DELETE FROM employees;"
        verdict_del, _, _ = self.guardrails.validate_sql_policy(unscoped_del)
        self.assertEqual(verdict_del, SecurityVerdict.ALLOW_WITH_CONFIRMATION)

        # A semicolon inside a string literal is not a stacked query
        verdict_lit, _, _ = self.guardrails.validate_sql_policy("SELECT * FROM employees WHERE role = 'a;b';")
        self.assertEqual(verdict_lit, SecurityVerdict.ALLOW_AUTO)

    # 7. Full API Contract Tests
    def test_api_endpoints(self):
        res_tables = self.client.get("/api/v1/tables")
        self.assertEqual(res_tables.status_code, 200)
        self.assertIn("tables", res_tables.json())

        res_ctx = self.client.get("/api/v1/session/test_api_session/context")
        self.assertEqual(res_ctx.status_code, 200)
        self.assertIn("turn_count", res_ctx.json())

        # Test user custom/edited SQL execution endpoint
        res_custom_sql = self.client.post("/api/v1/sql/execute", json={
            "session_id": "test_api_session",
            "sql": "SELECT emp_id, salary FROM employees LIMIT 2;"
        })
        self.assertEqual(res_custom_sql.status_code, 200)
        self.assertIn("data_rows", res_custom_sql.text)

        res_ui = self.client.get("/")
        self.assertEqual(res_ui.status_code, 200)
        self.assertIn("QueryPilot", res_ui.text)

    @classmethod
    def tearDownClass(cls):
        # The API test mounts employees into the app's real database; remove it again
        if not cls.api_had_employees:
            import sqlite3
            with sqlite3.connect(cls.api_ingestor.db_path) as conn:
                conn.execute('DROP TABLE IF EXISTS "employees";')
            cls.api_ingestor.table_metadata.pop("employees", None)
        if cls.db_path.exists():
            try:
                os.remove(cls.db_path)
            except Exception:
                pass

if __name__ == "__main__":
    unittest.main(verbosity=2)
