from io import BytesIO

from pypdf import PdfReader

import config


class DocumentError(ValueError):
    """An uploaded PDF cannot be used by the RAG pipeline."""


def extract_and_chunk(pdf_bytes: bytes) -> list[dict[str, int | str]]:
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise DocumentError("This PDF is password protected. Please upload an unlocked PDF.")
        if len(reader.pages) > config.MAX_PAGES:
            raise DocumentError(f"Please upload a PDF with no more than {config.MAX_PAGES} pages.")

        chunks: list[dict[str, int | str]] = []
        step = config.CHUNK_SIZE - config.CHUNK_OVERLAP
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            for start in range(0, len(text), step):
                part = text[start : start + config.CHUNK_SIZE].strip()
                if part:
                    chunks.append({"page": page_number, "text": part})
                if len(chunks) > config.MAX_CHUNKS:
                    raise DocumentError(
                        f"This PDF is too large to process. Please use a document that produces at most {config.MAX_CHUNKS} text sections."
                    )
        if not chunks:
            raise DocumentError("No selectable text was found. Please upload a text-based PDF.")
        return chunks
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("We couldn't read this PDF. Please check the file and try again.") from exc
