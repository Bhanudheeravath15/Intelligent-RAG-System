import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai

import config


client = genai.Client(api_key=config.GEMINI_API_KEY)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def load_index():
    return faiss.read_index(str(config.FAISS_INDEX))


def load_chunks():
    with open(config.CHUNKS_FILE, "rb") as f:
        return pickle.load(f)


def embed_question(question):
    embedding = embedding_model.encode(
        question,
        convert_to_numpy=True
    )

    return embedding.astype(np.float32).reshape(1, -1)


def search_index(index, question_embedding):

    distances, indices = index.search(
        question_embedding,
        k=8
    )

    candidates = indices[0].tolist()

    print("FAISS candidates:", candidates)

    return candidates


def rerank_chunks(question, candidates, chunks):

    pairs = []
    valid_candidates = []

    for index in candidates:

        if index == -1:
            continue

        pairs.append(
            (
                question,
                chunks[index]["text"]
            )
        )

        valid_candidates.append(index)

    scores = reranker.predict(pairs)

    print("Reranker scores:", scores)

    ranked = sorted(
        zip(valid_candidates, scores),
        key=lambda x: x[1],
        reverse=True
    )

    top_results = ranked[:3]

    final_indices = [
        index for index, score in top_results
    ]

    print("Final indices:", final_indices)

    return final_indices


def get_context(indices, chunks):

    context = ""
    sources = []

    for index in indices:

        chunk = chunks[index]

        context += (
            f"[Page {chunk['page']}]\n"
            f"{chunk['text']}\n\n"
        )

        sources.append(chunk["page"])

    return context, sorted(set(sources))


def ask_gemini(context, question, history):

    prompt = f"""
You are answering questions about an uploaded PDF.

Use the PDF context to answer the question.

Previous conversation:
{history}

PDF context:
{context}

Current question:
{question}

Give a clear and natural answer.

If the answer is not available in the PDF context, say:
"I couldn't find the answer in the uploaded PDF."
"""

    response = client.models.generate_content(
        model=config.GEN_MODEL,
        contents=prompt
    )

    return response.text


def ask_question(question, history=""):

    index = load_index()
    chunks = load_chunks()

    # Include the previous question when searching.
    # This helps with questions like:
    # "How is it different from BCNF?"
    search_question = question

    if history:
        search_question = history + "\n" + question

    question_embedding = embed_question(
        search_question
    )

    candidates = search_index(
        index,
        question_embedding
    )

    final_indices = rerank_chunks(
        question,
        candidates,
        chunks
    )

    context, sources = get_context(
        final_indices,
        chunks
    )

    answer = ask_gemini(
        context,
        question,
        history
    )

    return answer, context, sources


def main():

    index = load_index()
    chunks = load_chunks()

    question = input("Ask a question: ")

    question_embedding = embed_question(question)

    candidates = search_index(
        index,
        question_embedding
    )

    final_indices = rerank_chunks(
        question,
        candidates,
        chunks
    )

    context, sources = get_context(
        final_indices,
        chunks
    )

    print("\nRetrieved Context:\n")
    print(context)

    print("\nSources:")
    print(sources)

    answer = ask_gemini(
        context,
        question,
        ""
    )

    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()