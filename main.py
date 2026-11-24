"""
QueryPilot Root Launcher.
Directly starts the QueryPilot system server.
Zero emojis used throughout this file.
"""

import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(backend_dir))

import uvicorn
from app.config import settings

if __name__ == "__main__":
    print("=" * 70)
    print("QueryPilot: Agentic Generative AI System for Conversational")
    print("Natural Language-to-SQL Generation, Autonomous Self-Correction,")
    print("and Insight Visualisation")
    print("=" * 70)
    print(f"System Version: {settings.version}")
    print("Web Dashboard:  http://localhost:8000")
    print("API Specs:      http://localhost:8000/docs")
    print("=" * 70)
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=False)
