"""Convenience launcher: starts the FastAPI backend on :8000.
Run the Next.js dev server in a separate terminal:

    cd dashboard && npm run dev

Then open http://localhost:3000
"""
import uvicorn
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    uvicorn.run("api.server:app", host="127.0.0.1", port=8000, reload=False, log_level="info")
