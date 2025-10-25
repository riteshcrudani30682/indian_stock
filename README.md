# Indian Stock Market Technical Analysis Bot

This Python script implements a technical analysis bot specifically designed for the Indian stock market. It uses Yahoo Finance for data fetching and TA-Lib for calculating various technical indicators.

## Features

### Stock Analysis Bot
- Fetches real-time and historical data for Indian stocks using Yahoo Finance
- Calculates key technical indicators:
  - Relative Strength Index (RSI)
  - Moving Average Convergence Divergence (MACD)
  - Bollinger Bands
- Generates buy/sell signals based on indicator combinations
- Includes error handling and logging
- Focuses on top Indian stocks (configurable)

### Local LLM Chatbot (NEW!)
- Run large language models locally using GGUF files
- Automatic scanning for GGUF models on your system
- Web-based chat interface powered by Streamlit
- Support for CPU and GPU inference
- Streaming responses for real-time interaction
- Configurable model parameters (context size, temperature, etc.)
- No internet required - 100% local and private

## Prerequisites

- Python 3.8 or higher
- TA-Lib installation (see installation instructions below)

## Installation

1. Clone this repository or download the files
2. Install TA-Lib:
   - Windows: Download and install the appropriate wheel file from [here](https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib)
   - Linux: `sudo apt-get install ta-lib`
   - macOS: `brew install ta-lib`

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Stock Analysis Bot

Run the script:
```bash
python technical_analysis_bot.py
```

The script will analyze the configured stocks and output:
- Current stock price
- RSI value
- MACD indicators
- Current signal (BUY/SELL/HOLD)
- Bollinger Bands position

### Local LLM Chatbot

1. **Get a GGUF model:**
   - Download GGUF models from Hugging Face (e.g., from TheBloke's repositories)
   - Popular options: Llama 2, Mistral, Phi, etc.
   - Place models in a common location like `~/models` or `~/Downloads`

2. **Run the chatbot:**
   ```bash
   python run_chatbot.py
   ```

3. **Using the chatbot:**
   - Click "Scan Models" in the sidebar to find GGUF files
   - Select a model from the dropdown
   - Adjust model parameters (context size, threads, GPU layers)
   - Click "Load Model"
   - Start chatting!

4. **Model Parameters:**
   - **Context Size**: Maximum conversation length (higher = more memory)
   - **CPU Threads**: More threads = faster inference
   - **GPU Layers**: Offload layers to GPU for faster performance (requires CUDA)

5. **Generation Settings:**
   - **Temperature**: Controls randomness (0.0 = deterministic, 1.0+ = creative)
   - **Max Tokens**: Maximum response length
   - **Top P**: Nucleus sampling for better quality

## Customization

You can modify the `symbols` list in the `IndianStockAnalyzer` class to analyze different stocks. Make sure to use the correct Yahoo Finance symbols (usually with .NS suffix for NSE-listed stocks).

## Chatbot Module Structure

```
chatbot/
├── __init__.py           # Package initialization
├── config.py             # Configuration settings
├── model_scanner.py      # GGUF model discovery
├── llm_handler.py        # Model loading and inference
└── chatbot_ui.py         # Streamlit web interface
```

## Troubleshooting

### Chatbot Issues

**Model won't load:**
- Ensure the file is a valid GGUF format
- Check available RAM (models require 4-16GB typically)
- Try reducing context size or using a smaller model

**Slow responses:**
- Increase CPU threads in model parameters
- Use a smaller model (7B instead of 13B/70B)
- Enable GPU layers if you have a CUDA-compatible GPU

**Out of memory:**
- Reduce context size
- Use a quantized model (Q4, Q5 instead of Q8)
- Close other applications

**No models found:**
- Click "Add custom search path" and enter your model directory
- Ensure files have `.gguf` extension
- Check file permissions

### Where to get GGUF models:
- Hugging Face: https://huggingface.co/models?search=gguf
- TheBloke's repositories (popular quantized models)
- llama.cpp compatible models

## Notes

- **Stock Analysis Bot**: For educational purposes only. Always do your own research and consider multiple factors before making investment decisions.
- **Local LLM Chatbot**: Runs completely offline for privacy. Model quality depends on the GGUF file you use.
