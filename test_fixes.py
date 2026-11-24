import asyncio
import sys
from pathlib import Path

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from app.module1_ingestion import CSVSchemaIngestor, MetadataSchemaLinker
from app.module2_cop_parser import CoPSQLParser
from app.module3_execution_sandbox import TransactionalExecutionEngine
from app.module4_context_manager import DeepConversationalContextEngine
from app.module5_insight_visualizer import InsightVisualizerEngine
from app.module6_security_guardrails import TransactionalSecurityGuardrails
from app.agent_orchestrator import AgentOrchestrator

async def run_tests():
    # Initialize all components
    ingestor = CSVSchemaIngestor(db_path=settings.sqlite_db_path)
    linker = MetadataSchemaLinker(ingestor=ingestor)
    parser = CoPSQLParser(settings=settings)
    executor = TransactionalExecutionEngine(
        db_path=settings.sqlite_db_path,
        data_dir=settings.data_dir,
        snapshots_dir=settings.snapshots_dir
    )
    context_engine = DeepConversationalContextEngine()
    visualizer = InsightVisualizerEngine()
    guardrails = TransactionalSecurityGuardrails(
        snapshots_dir=settings.snapshots_dir,
        data_dir=settings.data_dir
    )
    orchestrator = AgentOrchestrator(
        ingestor=ingestor,
        linker=linker,
        parser=parser,
        executor=executor,
        context_engine=context_engine,
        visualizer=visualizer,
        guardrails=guardrails
    )

    # Ingest CSV data from the data directory
    for csv_f in settings.data_dir.glob("*.csv"):
        ingestor.ingest_csv(csv_f)

    test_questions = [
        "Show all employees.",
        "Find employees earning more than 60000.",
        "Find Engineering employees earning more than 70000.",
        "Find the top 3 highest-paid employees.",
        "Calculate average salary in each department.",
        "Find employees earning above their department's average salary.",
        "Find the second-highest-paid employee.",
        "Count employees managed by each manager.",
        "Find departments with more than 2 employees.",
        "Find projects with a budget greater than 80000.",
        "Find employees who joined between 2020 and 2022.",
        "Find managers who manage more than 2 employees and have active projects."
    ]

    print("\n" + "="*80)
    print(f"QueryPilot Prompt Improvement Test Suite")
    print("="*80 + "\n")

    for i, question in enumerate(test_questions, 1):
        print(f"Test {i}: {question}")
        events = []
        try:
            # Use a unique session for each test
            async for ev in orchestrator.execute_query_stream(
                session_id=f"test_fix_{i}",
                raw_query=question
            ):
                events.append(ev)

            # Extract the generated SQL and the final result
            generated_sql = "Not found"
            result_rows = "No data"
            
            for ev in events:
                if ev["event"] == "sql_generated":
                    generated_sql = ev["data"]["sql"]
                if ev["event"] == "data_rows":
                    result_rows = ev["data"]["rows"]

            print(f"  Generated SQL: {generated_sql}")
            print(f"  Result Rows: {result_rows}")
        except Exception as e:
            print(f"  Error executing query: {e}")
        
        print("-" * 40)

if __name__ == "__main__":
    asyncio.run(run_tests())
