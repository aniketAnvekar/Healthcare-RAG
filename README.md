# Healthcare RAG Application

A complete Retrieval-Augmented Generation (RAG) system for querying healthcare clinical guidelines using Ollama and LangChain.

## Features

✅ **Document Processing**: Automatic chunking and processing of healthcare documents  
✅ **Vector Search**: FAISS-based vector store for efficient document retrieval  
✅ **LLM Integration**: Uses Ollama for local LLM inference (no API keys required)  
✅ **Interactive CLI**: User-friendly command-line interface for asking questions  
✅ **Source Attribution**: Shows which parts of the document were used for answers  
✅ **Customizable**: Easy to modify models, parameters, and documents  

## Prerequisites

1. **Python 3.8+**: Make sure Python is installed
2. **Ollama**: Download and install from [ollama.ai](https://ollama.ai)
3. **Required Ollama Models**:
   - `nomic-embed-text` (for embeddings)
   - `llama2` or `llama3.2` (for language model)

## Installation

### Step 1: Install Ollama

Download from [ollama.ai](https://ollama.ai) and follow the installation instructions for your OS.

### Step 2: Pull Required Models

Open a terminal and run:

```bash
ollama pull nomic-embed-text
ollama pull llama2
```

Or if you prefer a more advanced model:
```bash
ollama pull llama3.2
```

### Step 3: Start Ollama Server

Run Ollama (it will listen on `http://localhost:11434` by default):

```bash
ollama serve
```

Keep this terminal running in the background.

### Step 4: Install Python Dependencies

In the project directory, create a virtual environment and install dependencies:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Option 1: Run Example Queries

```bash
python rag_system.py
```

This will run the system with predefined example questions.

### Option 2: Interactive Mode (Recommended)

```bash
python interactive.py
```

Then ask questions interactively. Type `help` for available commands.

### Option 3: Use as Python Module

```python
from rag_system import HealthcareRAGSystem

# Initialize system
rag = HealthcareRAGSystem()
rag.initialize()

# Ask a question
response = rag.ask("What are the diagnostic criteria for Type 2 diabetes?")
print(response['result'])
```

## Configuration

Edit `config.py` to customize:

- **Embedding Model**: Change `EMBEDDING_MODEL` (default: `nomic-embed-text`)
- **LLM Model**: Change `LLM_MODEL` (default: `llama2`)
- **Chunk Size**: Adjust `CHUNK_SIZE` for document splitting
- **Retrieval Results**: Change `RETRIEVAL_K` to get more/fewer source documents
- **LLM Temperature**: Adjust `LLM_TEMPERATURE` for more/less creative responses

## Project Structure

```
Healthcare-RAG/
├── config.py                          # Configuration settings
├── rag_system.py                      # Main RAG system class
├── interactive.py                     # Interactive CLI interface
├── requirements.txt                   # Python dependencies
├── data/
│   └── healthcare_clinical_guidelines.txt  # Healthcare document
└── vector_store/                      # FAISS vector store (auto-created)
    └── index.faiss
    └── index.pkl
```

## Example Questions

- "What are the diagnostic criteria for Type 2 diabetes?"
- "What is the first-line pharmacological treatment?"
- "What are the lifestyle modification recommendations?"
- "How should patients be monitored?"
- "What are the complications prevention strategies?"

## Adding Your Own Documents

1. Add `.txt` files to the `data/` folder
2. Update `DOCUMENT_PATH` in `config.py`
3. The system will automatically process and index the new document

## Troubleshooting

### Problem: "Connection refused" error

**Solution**: Make sure Ollama server is running:
```bash
ollama serve
```

### Problem: Model not found error

**Solution**: Pull the required models:
```bash
ollama pull nomic-embed-text
ollama pull llama2
```

### Problem: Slow responses

**Cause**: Depends on your hardware. First response may be slow.  
**Solution**: Consider using a faster model like `mistral` instead of `llama2`

```bash
ollama pull mistral
```

Then update `config.py`:
```python
LLM_MODEL = "mistral"
```

## Performance Tips

1. **Faster Inference**: Use smaller models (mistral, neural-chat)
2. **Better Quality**: Use larger models (llama3.2, neural-chat)
3. **Adjust Chunk Size**: Smaller chunks = more precise retrieval
4. **GPU Acceleration**: Ollama uses GPU if available (NVIDIA/Metal)

## API Reference

### HealthcareRAGSystem Class

```python
from rag_system import HealthcareRAGSystem

rag = HealthcareRAGSystem()

# Initialize system
rag.initialize()

# Ask a question
response = rag.ask("Your question here")

# Or with context display
rag.query_with_context("Your question here", verbose=True)
```

## Future Enhancements

- [ ] REST API endpoint
- [ ] Web UI interface
- [ ] Support for multiple documents
- [ ] Document metadata tagging
- [ ] Conversation history tracking
- [ ] Response confidence scoring
- [ ] Custom prompt templates

## License

MIT License

## Support

For issues or questions, please create an issue in the repository.

---

**Last Updated**: March 2024  
**Version**: 1.0
