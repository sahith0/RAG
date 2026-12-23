# Local Ollama RAG

A minimal RAG (Retrieval-Augmented Generation) script that embeds local Markdown files, retrieves the most relevant paragraphs using cosine similarity, and feeds them to Ollama for grounded answers.

## How It Works

1. **Load & Chunk:** Reads all `.md` files inside the `docs/` folder and splits them into paragraphs.
2. **Embed:** Sends the chunks to Ollama's `/api/embed` endpoint (`nomic-embed-text`) and stores their vectors in a NumPy matrix.
3. **Retrieve:** Embeds your question, computes cosine similarity against all chunk vectors, and picks the top 3 matches.
4. **Generate:** Passes the retrieved context and your question to Ollama's `/api/chat` endpoint (`qwen3:4b-instruct`), instructing it to answer using only the provided context.

## Prerequisites

- **Python 3.9+**
- **[Ollama](https://ollama.com/)** installed and running locally at `http://localhost:11434`
- The required Ollama models pulled locally:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct


SETUP:https://github.com/sahith0/RAG.git

    1.Clone the repository:

        git clone [https://github.com/sahith0/RAG.git](https://github.com/sahith0/RAG.git)
        cd Rag

    2.Create and activate a virtual environment (optional, recommended):
        python -m venv .venv
        # Windows
        .venv\Scripts\activate
        # macOS / Linux
        source .venv/bin/activate

    3.Install dependencies:
        pip install numpy requests

    4.Add your documents:

        Place one or more .md files inside a docs/ folder in the project root (for example, docs/handbook.md). Paragraphs should be separated by blank lines.

USAGE:

    Make sure Ollama is running, then run the script:

        python main.py

    Type your question at the ask: prompt and press Enter. Press Ctrl+C to exit.

CONFIGURATION:

    You can change the Ollama URL or models directly at the top of the script:

        ollama = "http://localhost:11434"
        embed_model = "nomic-embed-text"
        chat_model = "qwen3:4b-instruct"