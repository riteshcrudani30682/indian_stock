# Local LLM Chatbot - Quick Start Guide

## What is this?

A completely local, private chatbot that runs AI language models on your computer. No data is sent to external servers.

## Prerequisites

1. **Python 3.8+** installed
2. **4-16GB RAM** (depending on model size)
3. **A GGUF model file** (download from Hugging Face)

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

**Note for GPU users:**
If you have an NVIDIA GPU with CUDA, install the GPU-enabled version:
```bash
CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

## Getting a Model

### Option 1: Download from Hugging Face

Visit these popular repositories:
- [TheBloke's GGUF Models](https://huggingface.co/TheBloke?search_models=gguf)
- [Microsoft Phi Models](https://huggingface.co/microsoft/phi-2-gguf)

Recommended starter models (smaller, faster):
- `phi-2.Q4_K_M.gguf` (~1.6GB) - Great quality, small size
- `mistral-7b-instruct-v0.2.Q4_K_M.gguf` (~4GB) - Excellent general purpose
- `llama-2-7b-chat.Q4_K_M.gguf` (~4GB) - Popular, reliable

### Option 2: Example Download Command

```bash
# Create models directory
mkdir -p ~/models
cd ~/models

# Example: Download Phi-2 (small, fast model)
wget https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_K_M.gguf
```

## Running the Chatbot

```bash
# From the project root directory
python run_chatbot.py
```

The web interface will open at: `http://localhost:8501`

## First Time Setup

1. **Scan for Models**
   - Click "Scan Models" button in the sidebar
   - Or add a custom path where your models are stored

2. **Select a Model**
   - Choose from the dropdown list
   - Check the model size to ensure it fits in RAM

3. **Configure Parameters** (recommended defaults)
   - Context Size: 2048
   - CPU Threads: 4
   - GPU Layers: 0 (or higher if you have CUDA GPU)

4. **Load Model**
   - Click "Load Model" button
   - Wait for loading (may take 10-60 seconds)

5. **Start Chatting!**
   - Type your message in the chat input
   - Responses will stream in real-time

## Tips for Better Performance

### Speed Optimization
- **More CPU threads**: Set to number of CPU cores
- **Use GPU**: If available, set GPU layers to 20-40
- **Smaller models**: Q4 quantization is fastest

### Quality Optimization
- **Higher temperature** (0.8-1.0): More creative responses
- **Lower temperature** (0.3-0.5): More focused, factual responses
- **Larger context**: Remembers more conversation history

### Memory Management
- **Reduce context size**: If running out of RAM
- **Lower quantization**: Q4 uses less RAM than Q5/Q8
- **Close other apps**: Free up system memory

## Common Issues

**"Model not found"**
- Ensure file ends with `.gguf`
- Check file permissions
- Try adding custom search path

**"Out of memory"**
- Use smaller model (7B instead of 13B)
- Reduce context size to 1024 or 512
- Close other applications

**"Slow responses"**
- Increase CPU threads
- Use GPU if available
- Try a smaller/faster model

## Model Size Guide

| Model Type | RAM Needed | Speed | Quality |
|------------|-----------|-------|---------|
| Phi-2 Q4   | 2-4GB     | Fast  | Good    |
| 7B Q4      | 4-6GB     | Medium| Great   |
| 13B Q4     | 8-10GB    | Slow  | Excellent|
| 70B Q4     | 40GB+     | Very Slow | Best |

## Advanced Usage

### Using with GPU (NVIDIA)

```bash
# Install GPU version
CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python --force-reinstall --no-cache-dir

# Set GPU Layers to 20-40 in the UI
```

### Command Line Testing

```bash
# Test model scanner
cd chatbot
python model_scanner.py

# Test model loading (requires model path)
python llm_handler.py /path/to/your/model.gguf
```

## Privacy & Security

- All processing happens locally on your computer
- No internet connection required after model download
- No data sent to external servers
- Complete privacy for sensitive conversations

## Next Steps

1. Experiment with different models
2. Adjust temperature and parameters for your use case
3. Try different quantization levels (Q4, Q5, Q8)
4. Explore GPU acceleration if available

Enjoy your private AI assistant!
