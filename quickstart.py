#!/usr/bin/env python3
"""
Quick Start Guide for Healthcare RAG System
Run this script to verify setup and test the system
"""

import subprocess
import sys
from pathlib import Path

def check_python():
    """Check Python version"""
    version = sys.version_info
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    return version >= (3, 8)

def check_ollama():
    """Check if Ollama is running"""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/version")
        if response.status_code == 200:
            print("✓ Ollama server is running")
            return True
    except:
        print("✗ Ollama server is not running")
        print("  Start Ollama with: ollama serve")
        return False

def check_models():
    """Check if required models are installed"""
    try:
        import requests
        from config import LLM_MODEL, EMBEDDING_MODEL
        
        models_needed = {
            EMBEDDING_MODEL: "Embedding model",
            LLM_MODEL: "Language model"
        }
        
        response = requests.get("http://localhost:11434/api/tags")
        installed_models = [model['name'].split(':')[0] for model in response.json()['models']]
        
        all_present = True
        for model, description in models_needed.items():
            if model in installed_models:
                print(f"✓ {model} ({description})")
            else:
                print(f"✗ {model} ({description}) - Missing!")
                print(f"  Install with: ollama pull {model}")
                all_present = False
        
        return all_present
    except Exception as e:
        print(f"✗ Could not check models: {e}")
        return False

def check_dependencies():
    """Check if Python dependencies are installed"""
    required_packages = [
        'langchain',
        'langchain_community',
        'langchain_ollama',
        'faiss',
        'requests'
    ]
    
    all_present = True
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - Missing!")
            print(f"  Install with: pip install {package}")
            all_present = False
    
    return all_present

def test_rag_system():
    """Test the RAG system"""
    try:
        from rag_system import HealthcareRAGSystem
        
        print("\n" + "="*60)
        print("Testing RAG System...")
        print("="*60)
        
        rag = HealthcareRAGSystem()
        rag.initialize()
        
        # Test with a simple query
        print("\n📝 Testing with sample query...")
        response = rag.ask("What is Type 2 diabetes?")
        
        if response and response.get('result'):
            print("✓ RAG System is working!")
            print(f"\nSample Response:\n{response['result'][:200]}...\n")
            return True
        else:
            print("✗ RAG System test failed")
            return False
            
    except Exception as e:
        print(f"✗ RAG System test failed: {e}")
        return False

def main():
    """Run all checks"""
    print("\n" + "="*60)
    print("HEALTHCARE RAG SYSTEM - QUICK START CHECK")
    print("="*60 + "\n")
    
    checks = {
        "Python Version": check_python,
        "Ollama Server": check_ollama,
        "Required Models": check_models,
        "Python Dependencies": check_dependencies,
        "RAG System": test_rag_system,
    }
    
    results = {}
    for check_name, check_func in checks.items():
        print(f"\n{check_name}:")
        print("-" * 40)
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"✗ Error during check: {e}")
            results[check_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for check_name, result in results.items():
        status = "✓" if result else "✗"
        print(f"{status} {check_name}")
    
    print(f"\nPassed: {passed}/{total}\n")
    
    if passed == total:
        print("🎉 All checks passed! Ready to go!")
        print("\nRun one of these commands:")
        print("  • python rag_system.py       (Run example queries)")
        print("  • python interactive.py      (Interactive mode)")
    else:
        print("⚠️  Some checks failed. Please fix the issues above.")
        print("\nSetup Instructions:")
        print("1. Install Ollama from https://ollama.ai")
        print("2. Run: ollama pull nomic-embed-text")
        print("3. Run: ollama pull llama2")
        print("4. Run: ollama serve (in a separate terminal)")
        print("5. Run: pip install -r requirements.txt")
        print("6. Run this script again")

if __name__ == "__main__":
    main()
