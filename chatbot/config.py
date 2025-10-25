"""
Configuration file for the Local LLM Chatbot
"""

import os
from pathlib import Path

# Default model search paths
DEFAULT_MODEL_PATHS = [
    os.path.join(Path.home(), "models"),
    os.path.join(Path.home(), ".cache", "huggingface", "hub"),
    os.path.join(Path.home(), "Downloads"),
    os.getcwd(),
]

# Default model parameters
DEFAULT_MODEL_PARAMS = {
    'n_ctx': 2048,          # Context window size
    'n_threads': 4,          # Number of CPU threads
    'n_gpu_layers': 0,       # GPU layers (0 = CPU only)
    'verbose': False         # Verbose output
}

# Default generation parameters
DEFAULT_GENERATION_PARAMS = {
    'max_tokens': 512,       # Maximum tokens to generate
    'temperature': 0.7,      # Sampling temperature
    'top_p': 0.9,           # Top-p (nucleus) sampling
    'top_k': 40,            # Top-k sampling
    'repeat_penalty': 1.1,  # Repetition penalty
}

# Streamlit configuration
STREAMLIT_CONFIG = {
    'page_title': 'Local LLM Chatbot',
    'page_icon': '🤖',
    'layout': 'wide'
}
