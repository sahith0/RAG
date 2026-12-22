import numpy as np
import requests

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


while True:
    que = input("ask ollama: ")
    if que.strip().lower() in ("q", "quit"):
        break

        print(ask_llm(que))
