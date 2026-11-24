"""
QueryPilot Backend Entrypoint.
Runs the FastAPI server with Uvicorn ASGI.
Zero emojis used throughout this file.
"""

import uvicorn
from app.config import settings

if __name__ == "__main__":
    print(f"Starting {settings.app_name} v{settings.version} on http://localhost:8000")
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)
