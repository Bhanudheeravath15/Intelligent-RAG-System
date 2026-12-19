# Intelligent RAG System

Upload a text-based PDF and ask questions in everyday language. The app finds relevant passages, asks Google Gemini to write an answer from those passages, and shows the source page numbers.

## How it works

1. The app extracts text from the PDF you select.
2. It divides the text into small sections and finds the sections most related to your question using Gemini embeddings.
3. Gemini answers using those sections and includes page references.

The document and its extracted text are processed for each question. This app does not save uploaded PDFs or chat history. Avoid uploading confidential documents. The first version supports text-based PDFs up to 4 MB and 120 pages; scanned image PDFs need OCR and are not supported.

## Run locally

1. Install Python 3.10 or newer.
2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Set your [Google Gemini API key](https://aistudio.google.com/apikey) as an environment variable named `GEMINI_API_KEY`.

   PowerShell:

   ```powershell
   $env:GEMINI_API_KEY = "your-key"
   ```

   macOS/Linux:

   ```bash
   export GEMINI_API_KEY="your-key"
   ```

4. Start the app:

   ```bash
   uvicorn app:app --reload
   ```

5. Open [http://localhost:8000](http://localhost:8000).

## Deploy to Vercel

1. Import this GitHub repository into Vercel.
2. In the Vercel project settings, add `GEMINI_API_KEY` as an environment variable for Production (and Preview if needed).
3. Deploy. Vercel detects the FastAPI application in `app.py` and installs dependencies from `requirements.txt`.

The Gemini API key is used by the server and is never sent to the browser. The app uses Gemini's `gemini-embedding-001` embedding model and `gemini-3.5-flash-lite` answer model by default. You can override them with `GEMINI_EMBED_MODEL` and `GEMINI_GEN_MODEL`.

## Main files

- `index.html` — browser interface
- `app.py` — FastAPI routes for the page, health check, and PDF questions
- `ingest.py` — PDF text extraction and chunking
- `query.py` — Gemini embeddings, passage search, and answer generation
- `requirements.txt` — Python packages for deployment
