# Indian Stock Market Technical Analysis Bot

This Python application implements a comprehensive technical analysis tool specifically designed for the Indian stock market. It features a modern Streamlit web interface with AI-powered insights using local LLM (Ollama).

## Features

### Core Analysis
- Fetches real-time and historical data for Indian stocks using Yahoo Finance
- Covers 15+ sectors with NIFTY 500 stocks
- Calculates key technical indicators:
  - Relative Strength Index (RSI)
  - Moving Average Convergence Divergence (MACD)
  - Bollinger Bands
- Generates buy/sell signals based on indicator combinations
- Interactive Plotly charts with multiple timeframes (1mo, 3mo, 6mo, 1yr, 2yr, 5yr)
- Sector performance analysis and comparison
- Data export to Excel, CSV, and JSON

### AI-Powered Features (NEW!)
- **Stock Analysis**: Get AI-generated insights on stock performance and trends
- **Trading Recommendations**: Receive intelligent trading suggestions with reasoning
- **Indicator Explanations**: Understand technical indicators in plain language
- **Natural Language Q&A**: Ask questions about stocks and get AI answers
- **Market Summaries**: Generate comprehensive sector and market analysis
- **Local LLM**: All AI features run locally on your machine using Ollama

## Prerequisites

- Python 3.8 or higher
- TA-Lib installation (see installation instructions below)
- Ollama (optional, for AI features)

## Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd indian_stock
```

### 2. Install TA-Lib
   - **Windows**: Download and install the appropriate wheel file from [here](https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib)
   - **Linux**: `sudo apt-get install ta-lib`
   - **macOS**: `brew install ta-lib`

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Ollama (Optional - for AI Features)

To enable AI-powered analysis features, install Ollama:

#### Install Ollama
- **macOS/Linux**:
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```
- **Windows**: Download from [ollama.com](https://ollama.com/download)

#### Download an LLM Model
After installing Ollama, download a model:
```bash
# Recommended models:
ollama pull llama3.2          # Fast and efficient (3B parameters)
ollama pull llama3.1          # More powerful (8B parameters)
ollama pull mistral           # Alternative option
ollama pull gemma2            # Google's model
```

#### Start Ollama Server
```bash
ollama serve
```

### 5. Configure Environment Variables (Optional)
Copy the example environment file and customize:
```bash
cp .env.example .env
```

Edit `.env` to configure:
- `OLLAMA_MODEL`: Choose your preferred model (default: `llama3.2`)
- `OLLAMA_HOST`: Ollama server URL (default: `http://localhost:11434`)
- `ENABLE_LLM_FEATURES`: Enable/disable AI features (default: `true`)

## Usage

### Web Application (Recommended)
Launch the interactive Streamlit web interface:
```bash
streamlit run app.py
```

The web app will open in your browser with:
- **Price & Signals Tab**: Interactive candlestick charts with Bollinger Bands
- **Technical Indicators Tab**: RSI and MACD visualizations
- **AI Insights Tab** (if Ollama is running): AI-powered stock analysis and recommendations
- **Data Table Tab**: Detailed historical data
- **Export Data Tab**: Download data in Excel, CSV, or JSON formats
- **Sector Performance Tab**: Compare sectors with AI market summaries

### Command Line Interface
Run the basic analysis script:
```bash
python technical_analysis_bot.py
```

Or use the CLI tool:
```bash
python -m indian_stock_analysis.cli run
```

### Using AI Features

1. Ensure Ollama is running:
   ```bash
   ollama serve
   ```

2. Launch the app:
   ```bash
   streamlit run app.py
   ```

3. Check the sidebar for "AI Assistant Status" - it should show "Ollama Connected"

4. Navigate to the "AI Insights" tab to:
   - Get overall stock analysis
   - Receive trading recommendations
   - Understand technical indicators
   - Ask questions about stocks

5. In the "Sector Performance" tab, click "Generate AI Market Summary" for sector analysis

## Customization

You can modify the `symbols` list in the `IndianStockAnalyzer` class to analyze different stocks. Make sure to use the correct Yahoo Finance symbols (usually with .NS suffix for NSE-listed stocks).

### Changing AI Models
To use a different Ollama model, update your `.env` file:
```bash
OLLAMA_MODEL=mistral
```

Or change it directly in the sidebar when running the app.

## Troubleshooting

### AI Features Not Working

**Issue**: "Ollama Not Connected" in sidebar

**Solutions**:
1. Make sure Ollama is installed and running:
   ```bash
   ollama serve
   ```

2. Check if Ollama is accessible:
   ```bash
   curl http://localhost:11434/api/version
   ```

3. Verify you have models installed:
   ```bash
   ollama list
   ```

4. If no models are available, pull one:
   ```bash
   ollama pull llama3.2
   ```

**Issue**: AI responses are slow

**Solutions**:
- Use a smaller model (e.g., `llama3.2` instead of `llama3.1`)
- Ensure your machine has sufficient RAM (8GB+ recommended)
- Close other resource-intensive applications

**Issue**: "Ollama package not installed"

**Solution**:
```bash
pip install ollama
```

### TA-Lib Installation Issues

If you encounter TA-Lib installation errors:
- **Windows**: Use pre-compiled wheels from [here](https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib)
- **Linux**: Install build dependencies: `sudo apt-get install build-essential`
- **macOS**: Use Homebrew: `brew install ta-lib`

## Architecture

```
indian_stock/
├── app.py                          # Main Streamlit web application
├── technical_analysis_bot.py       # Core analysis engine
├── llm_advisor.py                  # AI/LLM integration module (NEW)
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment configuration template
├── indian_stock_analysis/          # Package directory
│   ├── __init__.py
│   ├── analyzer.py                # Analysis logic
│   ├── app.py                     # Package-level app
│   └── cli.py                     # Command-line interface
└── README.md
```

## Technologies Used

- **Python 3.8+**: Core programming language
- **Streamlit**: Web interface framework
- **Plotly**: Interactive charts and visualizations
- **yfinance**: Yahoo Finance data fetching
- **TA-Lib**: Technical analysis indicators
- **Pandas/NumPy**: Data manipulation and analysis
- **Ollama**: Local LLM inference
- **ollama-python**: Python client for Ollama

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is for educational purposes only.

## Disclaimer

**IMPORTANT**: This application is for educational and informational purposes only. It should not be considered as financial advice.

- AI-generated insights are based on technical indicators and historical data only
- Past performance does not guarantee future results
- Always conduct your own research and consult with qualified financial advisors
- The developers are not responsible for any financial losses incurred using this tool
- Trading and investing in stocks involves risk of loss

## Support

For issues, questions, or contributions:
1. Check the Troubleshooting section above
2. Review existing GitHub issues
3. Create a new issue with detailed information

## Acknowledgments

- Yahoo Finance for providing stock data
- TA-Lib community for technical analysis tools
- Ollama team for local LLM capabilities
- Streamlit for the excellent web framework
