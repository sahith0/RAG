# imports&configuration

from pathlib import Path

import numpy as np
import requests

ollama = "http://localhost:11434"
embed_model = "nomic-embed-text"
chat_model = "qwen3:4b-instruct"


# Helper Functions for Ollama
def embed(texts):
    r = requests.post(
        f"{ollama}/api/embed", json={"model": embed_model, "input": texts}
    )
    return np.array(r.json()["embeddings"])


def ask_llm(prompt):
    r = requests.post(
        f"{ollama}/api/chat",
        json={
            "model": chat_model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    return r.json()["message"]["content"]


# Loading & Chunking the Documents
chunks = []
for file in Path("docs").glob("*.md"):
    chunks += [
        p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()
    ]

chunck_vectors = embed(chunks)


# Retrieval (Cosine Similarity Search)
def retrive(question, k=3):
    q = embed([question])[0]
    scores = (
        chunck_vectors
        @ q
        / (np.linalg.norm(chunck_vectors, axis=1) * np.linalg.norm(q))
    )
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]


# Interactive Chat Loop (Generation)
while True:
    question = input("ask: ")
    if question.strip().lower() in ("q", "quit"):
        break
    context = "\n\n".join(retrive(question))
    prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know".
context:{context}
question: {question}"""
    print("\n" + ask_llm(prompt) + "\n")
