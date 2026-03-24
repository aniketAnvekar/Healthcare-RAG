#!/usr/bin/env python3
"""
Interactive CLI for the Healthcare RAG System
Allows users to ask questions about the healthcare document interactively
"""

from rag_system import HealthcareRAGSystem


def interactive_mode():
    """Run the RAG system in interactive mode"""
    
    print("\n" + "="*80)
    print("🏥 HEALTHCARE RAG SYSTEM - INTERACTIVE MODE")
    print("="*80)
    print("\nInitializing system...")
    
    # Initialize the RAG system
    rag_system = HealthcareRAGSystem()
    rag_system.initialize()
    
    print("\n" + "-"*80)
    print("You can now ask questions about the healthcare document.")
    print("Type 'exit' or 'quit' to end the session.")
    print("Type 'help' for available commands.")
    print("-"*80 + "\n")
    
    while True:
        try:
            # Get user input
            user_input = input("💬 Your question: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!\n")
                break
            elif user_input.lower() == 'help':
                print_help()
                continue
            elif not user_input:
                print("⚠️  Please enter a question.\n")
                continue
            
            # Ask the question
            rag_system.query_with_context(user_input, verbose=True)
            
        except KeyboardInterrupt:
            print("\n\n👋 Session ended.\n")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print("Please try again.\n")


def print_help():
    """Print help information"""
    help_text = """
    AVAILABLE COMMANDS:
    ─────────────────────────────────────────────────────────────
    
    • exit | quit | q     → End the session
    • help                → Show this help message
    • [your question]     → Ask a question about the document
    
    EXAMPLE QUESTIONS:
    ─────────────────────────────────────────────────────────────
    
    1. What are the diagnostic criteria for Type 2 diabetes?
    2. What medications are recommended for diabetes treatment?
    3. What lifestyle changes should diabetes patients make?
    4. What are the complications of Type 2 diabetes?
    5. How often should patients be monitored?
    
    ─────────────────────────────────────────────────────────────
    """
    print(help_text)


if __name__ == "__main__":
    interactive_mode()
