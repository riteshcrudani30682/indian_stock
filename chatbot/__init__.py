"""
Local LLM Chatbot Package
Supports GGUF model files with llama-cpp-python
"""

from .model_scanner import ModelScanner
from .llm_handler import LLMHandler

__version__ = "1.0.0"
__all__ = ["ModelScanner", "LLMHandler"]
