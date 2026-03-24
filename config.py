"""
Configuration settings for the Healthcare RAG System
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENT_PATH = DATA_DIR / "healthcare_clinical_guidelines.txt"
VECTOR_STORE_PATH = PROJECT_ROOT / "vector_store"

# Ollama Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"  # Specialized model for semantic search
LLM_MODEL = "llama3.2"  # Change to llama2, mistral, etc. if preferred

# RAG Configuration
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
RETRIEVAL_K = 5  # Number of documents to retrieve

# LLM Parameters
LLM_TEMPERATURE = 0.3
LLM_TOP_P = 0.9
LLM_TOP_K = 40

# Ensure data directory exists
DATA_DIR.mkdir(exist_ok=True)
VECTOR_STORE_PATH.mkdir(exist_ok=True)
