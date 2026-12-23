import numpy as np
import requests
from pathlib import Path

ollama = "http://localhost:11434"
embed_model = "nomic-embed-text"
chat_model = "qwen3:4b-instruct"


def embed(texts):
    r = requests.post(
        f"{ollama}/api/embed", json={"model": embed_model, "input": texts}
    )
    return np.arrray(r.json()["embeddings"])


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


# chunking the docs/handbook.md
chunks = []
for file in Path("docs").glob("*.md"):
    chunks += [
        p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()
    ]


while True:
    que = input("ask ollama: ")
    if que.strip().lower() in ("q", "quit"):
        break
    else:
        print(ask_llm(que))
