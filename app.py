from flask import Flask, render_template, request, session
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import ChatOllama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from src.prompt import system_prompt
import logging
import os
import uuid

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-this")

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# -----------------------------
# Config
# -----------------------------
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY is missing. Check your .env file.")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

INDEX_NAME = "medical-chatbot"
TOP_K = 3
OLLAMA_MODEL = "llama3.2:3b"
MAX_HISTORY_TURNS = 4  # last 4 user+assistant pairs

# In-memory chat memory (clears when app restarts)
MEMORY_STORE = {}

# -----------------------------
# Load models / retriever once
# -----------------------------
logger.info("Loading embedding model...")
embeddings = download_hugging_face_embeddings()

logger.info("Connecting to Pinecone index: %s", INDEX_NAME)
docsearch = PineconeVectorStore.from_existing_index(
    index_name=INDEX_NAME,
    embedding=embeddings
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": TOP_K}
)

logger.info("Loading Ollama model: %s", OLLAMA_MODEL)
chatModel = ChatOllama(
    model=OLLAMA_MODEL,
    temperature=0
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(chatModel, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

logger.info("App initialization complete.")


# -----------------------------
# Memory helpers
# -----------------------------
def get_session_id():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return session["session_id"]


def get_chat_history(session_id):
    return MEMORY_STORE.get(session_id, [])


def save_chat_turn(session_id, user_message, bot_message):
    history = MEMORY_STORE.get(session_id, [])
    history.append(HumanMessage(content=user_message))
    history.append(AIMessage(content=bot_message))

    max_messages = MAX_HISTORY_TURNS * 2
    MEMORY_STORE[session_id] = history[-max_messages:]


# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def index():
    get_session_id()
    return render_template("chat.html")


@app.route("/health")
def health():
    return {
        "status": "ok",
        "index_name": INDEX_NAME,
        "model": OLLAMA_MODEL,
        "top_k": TOP_K,
        "memory_turns": MAX_HISTORY_TURNS,
    }


@app.route("/clear", methods=["POST"])
def clear():
    session_id = get_session_id()
    MEMORY_STORE.pop(session_id, None)
    logger.info("Cleared chat memory for session %s", session_id)
    return {"status": "ok", "message": "Chat memory cleared."}


@app.route("/get", methods=["POST"])
def chat():
    try:
        msg = request.form.get("msg", "").strip()

        if not msg:
            return "Please enter a question."

        session_id = get_session_id()
        chat_history = get_chat_history(session_id)

        logger.info("User input: %s", msg)

        response = rag_chain.invoke({
            "input": msg,
            "chat_history": chat_history
        })

        answer = response.get("answer", "").strip()

        if not answer:
            answer = "Sorry, I could not generate a response."

        save_chat_turn(session_id, msg, answer)

        logger.info("Bot response generated successfully.")
        return answer

    except Exception as e:
        logger.exception("Error during chat response")
        return (
            "Sorry, something went wrong while processing your request. "
            "Please make sure Ollama is running and the Pinecone index is available."
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)