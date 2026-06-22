"""
main.py — Server FastAPI untuk Chatbot Moderasi Agama.
Menyajikan API endpoint /chat dan file statis frontend.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import webbrowser
from contextlib import asynccontextmanager

load_dotenv()

# ──────────────────────────────────────────────
# App Instance
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Membuka otomatis di browser saat server berjalan
    webbrowser.open("http://localhost:8000")
    yield

app = FastAPI(
    title="Chatbot Moderasi Agama",
    description="API untuk Chatbot Moderasi Beragama berbasis LangGraph + Groq",
    version="1.0.0",
    lifespan=lifespan,
)

# ──────────────────────────────────────────────
# Request / Response Models
# ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    answer: str
    intent: str
    context: str

# ──────────────────────────────────────────────
# API Routes
# ──────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Endpoint utama untuk mengirim pesan ke chatbot."""
    from backend.agent import chat

    if not request.message.strip():
        return JSONResponse(
            status_code=400,
            content={"detail": "Pesan tidak boleh kosong."},
        )

    try:
        result = await chat(request.message)
        return ChatResponse(
            answer=result["answer"],
            intent=result["intent"],
            context=result.get("context", ""),
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"detail": f"Terjadi kesalahan: {str(e)}"},
        )


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "Chatbot Moderasi Agama"}


# ──────────────────────────────────────────────
# Static Files & Frontend
# ──────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# Mount folder statis
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_frontend():
    """Melayani halaman utama."""
    return FileResponse(str(FRONTEND_DIR / "index.html"))

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Mengabaikan request favicon dari browser agar tidak muncul error 404 di terminal."""
    from fastapi import Response
    return Response(status_code=204)


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
