"""
Healthcare Document RAG System using Ollama and LangChain
This module provides a complete RAG pipeline for healthcare literature analysis
"""

import sys
from typing import List
from pathlib import Path

from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_ollama.embeddings import OllamaEmbeddings

from config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    DOCUMENT_PATH,
    VECTOR_STORE_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVAL_K,
    LLM_TEMPERATURE,
)


class HealthcareRAGSystem:
    """A complete RAG system for healthcare document analysis"""
    
    def __init__(self):
        """Initialize the RAG system with embeddings and LLM"""
        self.embeddings = None
        self.knowledge_base = None
        self.llm = None
        self.qa_chain = None
        self.documents = None
        
    def initialize_embeddings(self):
        """Initialize Ollama embeddings"""
        print(f"🔧 Initializing embeddings with model: {EMBEDDING_MODEL}")
        self.embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL
        )
        print("✓ Embeddings initialized successfully")
        
    def initialize_llm(self):
        """Initialize Ollama LLM"""
        print(f"🔧 Initializing LLM with model: {LLM_MODEL}")
        self.llm = Ollama(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            base_url=OLLAMA_BASE_URL
        )
        print("✓ LLM initialized successfully")
        
    def load_document(self) -> str:
        """Load the healthcare document"""
        if not DOCUMENT_PATH.exists():
            raise FileNotFoundError(f"Document not found at {DOCUMENT_PATH}")
        
        with open(DOCUMENT_PATH, 'r', encoding='utf-8') as f:
            document_text = f.read()
        
        print(f"✓ Document loaded: {len(document_text)} characters")
        return document_text
    
    def process_document(self, document_text: str):
        """Split document into chunks and create documents"""
        print("🔄 Processing document...")
        
        text_splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        
        text_chunks = text_splitter.split_text(document_text)
        self.documents = [Document(page_content=chunk) for chunk in text_chunks]
        
        print(f"✓ Document split into {len(self.documents)} chunks")
        if text_chunks:
            print(f"📝 Sample chunk:\n{text_chunks[0][:150]}...\n")
    
    def create_knowledge_base(self):
        """Create FAISS vector store from documents"""
        if not self.documents:
            raise ValueError("Documents not processed yet. Call process_document first.")
        
        if not self.embeddings:
            self.initialize_embeddings()
        
        print("🔨 Creating FAISS knowledge base...")
        self.knowledge_base = FAISS.from_documents(self.documents, self.embeddings)
        print("✓ Knowledge base created successfully!")
    
    def setup_qa_chain(self):
        """Setup the retrieval QA chain"""
        if not self.knowledge_base:
            raise ValueError("Knowledge base not created yet. Call create_knowledge_base first.")
        
        if not self.llm:
            self.initialize_llm()
        
        print("🔗 Setting up QA chain...")
        # Simple initialization - the actual chain logic is in the ask() method
        self.qa_chain = True
        print("✓ QA chain ready!")
    
    def initialize(self):
        """Complete initialization of the RAG system"""
        print("="*80)
        print("🚀 HEALTHCARE RAG SYSTEM INITIALIZATION")
        print("="*80 + "\n")
        
        # Load and process document
        document_text = self.load_document()
        self.process_document(document_text)
        
        # Initialize embeddings and LLM
        self.initialize_embeddings()
        self.initialize_llm()
        
        # Create knowledge base and QA chain
        self.create_knowledge_base()
        self.setup_qa_chain()
        
        print("\n" + "="*80)
        print("✅ RAG SYSTEM READY FOR QUERIES")
        print("="*80)
    
    def ask(self, question: str) -> dict:
        """
        Ask a question to the RAG system
        
        Args:
            question (str): The question to ask
            
        Returns:
            dict: Response with 'result' and 'source_documents'
        """
        if not self.qa_chain:
            raise ValueError("QA chain not initialized. Call initialize() first.")
        
        # Get relevant documents
        retriever = self.knowledge_base.as_retriever(search_kwargs={"k": RETRIEVAL_K})
        source_docs = retriever.invoke(question)
        
        # Format context
        formatted_context = "\n\n".join(
            f"Document {i+1}:\n{doc.page_content}" 
            for i, doc in enumerate(source_docs)
        )
        
        prompt = f"""Based on the following documents, answer the question.

Documents:
{formatted_context}

Question: {question}

Answer: """
        
        # Get response from LLM
        result = self.llm.invoke(prompt)
        
        return {
            "result": result,
            "source_documents": source_docs
        }
    
    def query_with_context(self, question: str, verbose: bool = True):
        """
        Ask a question and display results with source context
        
        Args:
            question (str): The question to ask
            verbose (bool): Whether to print detailed output
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"❓ QUESTION: {question}")
            print(f"{'='*80}")
        
        response = self.ask(question)
        
        if verbose:
            print(f"\n📝 ANSWER:\n{response['result']}")
            
            if response.get('source_documents'):
                print(f"\n📚 SOURCE DOCUMENTS ({len(response['source_documents'])} found):")
                for i, doc in enumerate(response['source_documents'], 1):
                    print(f"\n  [{i}] {doc.page_content[:150]}...")
        
        return response


def main():
    """Main function to demonstrate the RAG system"""
    
    # Initialize the system
    rag_system = HealthcareRAGSystem()
    rag_system.initialize()
    
    # Example queries
    example_questions = [
        "What are the diagnostic criteria for Type 2 diabetes?",
        "What is the first-line pharmacological treatment for Type 2 diabetes?",
        "What are the physical activity recommendations for diabetes patients?",
        "What are the monitoring requirements for diabetes patients?",
        "How should insulin therapy be managed?"
    ]
    
    print("\n" + "="*80)
    print("📋 RUNNING EXAMPLE QUERIES")
    print("="*80)
    
    for question in example_questions:
        rag_system.query_with_context(question, verbose=True)
        print("\n")
    
    return rag_system


if __name__ == "__main__":
    rag_system = main()
