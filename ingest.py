import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config


# Local embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def read_pdf(pdf_path):
    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def split_text(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200
    )

    chunks = []

    for page_data in pages:

        page_chunks = splitter.split_text(page_data["text"])

        for chunk in page_chunks:
            chunks.append({
                "text": chunk,
                "page": page_data["page"]
            })

    return chunks


def create_embeddings(chunks):

    print("Creating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings.astype(np.float32)


def store_embeddings(embeddings, chunks):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    config.INDEX_DIR.mkdir(exist_ok=True)

    faiss.write_index(
        index,
        str(config.FAISS_INDEX)
    )

    with open(config.CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)


def main():

    pdf_files = list(config.DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF found!")
        return

    pdf_path = pdf_files[0]

    print(f"Reading: {pdf_path.name}")

    pages = read_pdf(pdf_path)

    print(f"Total pages: {len(pages)}")

    chunks = split_text(pages)

    print(f"Total chunks: {len(chunks)}")

    embeddings = create_embeddings(chunks)

    store_embeddings(
        embeddings,
        chunks
    )

    print("Embeddings stored successfully!")


if __name__ == "__main__":
    main()