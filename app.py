from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import config
import ingest
import query

app = FastAPI(title="Intelligent RAG System", version="1.0.0")
INDEX_FILE = Path(__file__).with_name("index.html")


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(INDEX_FILE)


@app.get("/api/health")
async def health():
    return {"status": "ok", "gemini_configured": bool(config.GEMINI_API_KEY)}


@app.post("/api/ask")
async def ask(
    question: str = Form(...),
    history: str = Form(""),
    pdf: UploadFile = File(...),
):
    question = question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a question about your PDF.")
    if len(question) > 2000:
        raise HTTPException(status_code=400, detail="Please keep your question under 2,000 characters.")
    if not pdf.filename or not pdf.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    pdf_bytes = await pdf.read(config.MAX_FILE_BYTES + 1)
    if len(pdf_bytes) > config.MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Please upload a PDF no larger than 4 MB.")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="That file does not appear to be a valid PDF.")

    try:
        chunks = ingest.extract_and_chunk(pdf_bytes)
        answer, sources = query.answer_question(chunks, question, history)
        return {"answer": answer, "sources": sources}
    except ingest.DocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except query.GeminiUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        # Keep provider and server details out of the public response.
        raise HTTPException(status_code=502, detail="The AI service could not answer right now. Please try again.") from exc
