# Medical Chatbot (RAG + Ollama + Pinecone + Flask)

A medical document question-answering chatbot built with **Flask**, **LangChain**, **Pinecone**, **Hugging Face embeddings**, and **Ollama**.

This project uses a **Retrieval-Augmented Generation (RAG)** pipeline to answer user questions based on the contents of medical PDF documents. The application ingests PDF files, splits them into chunks, converts them into embeddings, stores them in Pinecone, retrieves relevant chunks for a user query, and generates answers using a **local Ollama model**.

---

## Features

- Loads and processes medical PDF documents from a local `data/` folder
- Splits text into smaller chunks for retrieval
- Generates embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Stores document embeddings in Pinecone
- Retrieves relevant chunks using vector similarity search
- Uses **Ollama** for local LLM inference
- Supports short-term conversation memory during an active app session
- Includes a Flask-based web chat interface
- Includes chat clear/reset functionality
- Includes basic health check endpoint
- Includes simple error handling for failed requests
- Keeps the stack low-cost / mostly local except for Pinecone

---

## Tech Stack

### Backend
- Python
- Flask
- LangChain
- Pinecone
- Ollama

### NLP / GenAI
- Retrieval-Augmented Generation (RAG)
- Hugging Face sentence embeddings
- Local LLM inference with `llama3.2:3b`

### Frontend
- HTML
- CSS
- Bootstrap
- jQuery

---

## Project Structure

```bash
Medical-Chatbot-llm/
│
├── app.py
├── store_index.py
├── requirements.txt
├── setup.py
├── README.md
├── .env
│
├── data/
│   └── *.pdf
│
├── src/
│   ├── helper.py
│   └── prompt.py
│
├── templates/
│   └── chat.html
│
└── static/
    └── style.css
```

---

## How the Project Works

### 1. Document Ingestion
The `store_index.py` script:
- loads PDF files from the `data/` folder
- extracts text from each PDF
- filters metadata
- splits text into smaller chunks
- generates embeddings for each chunk
- creates the Pinecone index if it does not exist
- clears the old vectors
- uploads the fresh chunks into Pinecone

### 2. Retrieval
When a user sends a question:
- the question is embedded
- Pinecone is queried for the most relevant chunks
- the top matching chunks are passed into the prompt as context

### 3. Response Generation
The app sends:
- retrieved context
- recent conversation history
- current user question

to the local **Ollama** model, which generates the final answer.

### 4. Chat Interface
The Flask app serves a simple web UI where the user can:
- ask questions
- view chatbot responses
- clear chat memory
- see a typing animation while the model responds

---

## Core Files

### `app.py`
Main Flask application.

Responsibilities:
- loads Pinecone index
- loads embedding model
- loads Ollama model
- builds the retriever
- builds the RAG chain
- handles chat requests
- manages short-term memory
- exposes `/health` and `/clear`

### `store_index.py`
Used to build or refresh the vector index from the medical PDF files.

Responsibilities:
- loads documents
- chunks them
- embeds them
- creates the Pinecone index if missing
- clears old vectors
- uploads new vectors

### `src/helper.py`
Contains helper functions for:
- loading PDFs
- filtering metadata
- splitting text
- loading embedding model

### `src/prompt.py`
Contains the system prompt used by the chatbot.

### `templates/chat.html`
Frontend chat interface.

### `static/style.css`
UI styling for the chatbot.

---

## Installation Guide

## 1. Clone the repository

```bash
git clone <your-repo-url>
cd Medical-Chatbot-llm
```

## 2. Create a virtual environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
FLASK_SECRET_KEY=your_random_secret_key
```

### Notes
- `PINECONE_API_KEY` is required
- `FLASK_SECRET_KEY` is recommended for session handling
- no OpenAI key is needed because this version uses **Ollama**

---

## Ollama Setup

Install Ollama first.

Then pull the model used by the project:

```bash
ollama pull llama3.2:3b
```

Make sure Ollama is running before launching the Flask app.

You can test Ollama locally with:

```bash
ollama run llama3.2:3b
```

---

## Pinecone Setup

This project uses a Pinecone index named:

```python
medical-chatbot
```

The embedding model used is:

```python
sentence-transformers/all-MiniLM-L6-v2
```

This model produces **384-dimensional embeddings**, so the Pinecone index must use:

- **dimension**: `384`
- **metric**: `cosine`

The project already handles index creation in `store_index.py`.

---

## Build / Refresh the Vector Index

Place your PDF files inside the `data/` folder.

Then run:

```bash
python store_index.py
```

This will:
- load the PDFs
- split the text into chunks
- generate embeddings
- create the Pinecone index if missing
- remove old vectors
- upload the new vectors

### Important
Do not run `store_index.py` repeatedly unless you actually want to refresh the index, because it is an ingestion script.

---

## Run the Application

Start the Flask app with:

```bash
python app.py
```

Then open:

```bash
http://localhost:8080
```

---

## Health Check Endpoint

The application includes a simple health endpoint:

```bash
http://localhost:8080/health
```

Example response:

```json
{
  "status": "ok",
  "index_name": "medical-chatbot",
  "model": "llama3.2:3b",
  "top_k": 3,
  "memory_turns": 4
}
```

---

## Clear Chat Memory

The application includes a clear-memory route used by the frontend button:

```bash
POST /clear
```

This clears the short-term in-memory chat history for the current session.

---

## Current Chatbot Behavior

The chatbot currently:
- answers based on retrieved medical document context
- remembers recent conversation history during the current app session
- forgets the history when the app restarts
- uses local Ollama inference instead of paid OpenAI API calls
- returns concise answers
- includes basic medical safety language in the system prompt

---

## Example Workflow

1. Add medical PDFs to `data/`
2. Run `python store_index.py`
3. Run `python app.py`
4. Open the chatbot in your browser
5. Ask questions about the indexed documents

---

## Known Limitations

- The chatbot is **not a diagnostic system**
- It is only as good as the documents indexed in Pinecone
- Short-term memory is stored in-memory only and resets when the app restarts
- Pinecone is still a cloud dependency
- Medical answers should not be treated as professional medical advice

---

## Future Improvements

Possible next upgrades:
- persistent chat history using SQLite
- local vector database option (FAISS or Chroma)
- response streaming
- better citation display
- stronger medical guardrails
- Dockerization
- production deployment setup
- automated tests
- improved prompt tuning
- retrieval tuning (`k`, chunk size, MMR, etc.)

---

## Safety Note

This chatbot is for **educational and informational purposes only**.  
It is **not a substitute for professional medical advice, diagnosis, or treatment**.  
If a user describes urgent or severe symptoms, they should seek immediate medical attention.
