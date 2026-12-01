# Copy this file to `config.py` and adjust the values for your environment.
# `config.py` is not versioned because it holds secrets.

MONGO_URI = "mongodb://localhost:27017/rag_chatbot"

# Secret used to sign session tokens. Change it in every environment, e.g. with:
#   python -c "import secrets; print(secrets.token_urlsafe(64))"
JWT_SECRET = "change-me"
JWT_EXPIRATION_HOURS = 24

CHROMA_PATH = "./chromadb_data"
UPLOADS_PATH = "./uploads"

DEFAULT_LLM = "llama3.2:3b"
DEFAULT_EMBED_MODEL = "snowflake-arctic-embed2"

OLLAMA_LLM_URL = "http://localhost:11434"
OLLAMA_EMBED_URL = "http://localhost:11434"
