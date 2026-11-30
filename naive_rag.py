"""Naive RAG: PDF -> chunks -> embeddings -> FAISS -> top-k -> LLM answer."""
import glob
import os

import faiss
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
TOP_K = 3
LLM_MODEL = "llama-3.3-70b-versatile"


def load_documents():
    """Step 1: read every PDF page by page."""
    pages = []
    for path in glob.glob(os.path.join(DATA_DIR, "*.pdf")):
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"source": os.path.basename(path), "page": i + 1, "text": text})
    return pages


def chunk_documents(pages):
    """Step 2: split pages into overlapping word chunks."""
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for p in pages:
        words = p["text"].split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            if piece:
                chunks.append({"source": p["source"], "page": p["page"], "text": piece})
    return chunks


def build_index(chunks, model):
    """Step 3: embed chunks and store them in a FAISS index."""
    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product = cosine (normalized)
    index.add(embeddings)
    return index


def retrieve(query, index, chunks, model):
    """Step 4: embed the question and fetch the top-k closest chunks."""
    q = model.encode([query], normalize_embeddings=True)
    scores, ids = index.search(q, TOP_K)
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0])]


def generate(query, results):
    """Step 5: send the retrieved context and the question to the LLM."""
    context = "\n\n".join(
        f"[{c['source']} p.{c['page']}]\n{c['text']}" for c, _ in results
    )
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content


def main():
    pages = load_documents()
    print(f"Loaded {len(pages)} pages")
    chunks = chunk_documents(pages)
    print(f"Created {len(chunks)} chunks")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index = build_index(chunks, model)
    print(f"FAISS index built with {index.ntotal} vectors\n")

    while True:
        query = input("Question (or 'quit'): ").strip()
        if query.lower() in {"quit", "exit", ""}:
            break
        results = retrieve(query, index, chunks, model)
        print("\n--- Retrieved chunks ---")
        for rank, (c, score) in enumerate(results, 1):
            print(f"{rank}. {c['source']} p.{c['page']} (score {score:.3f})")
            print(f"   {c['text'][:200]}...")
        print("\n--- Answer ---")
        print(generate(query, results), "\n")


if __name__ == "__main__":
    main()
