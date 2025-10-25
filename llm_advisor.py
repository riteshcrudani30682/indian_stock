"""
LLM Advisor Module for Stock Analysis using Ollama
Provides AI-powered insights and recommendations for Indian stock analysis
"""

import os
import json
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# Load environment variables
load_dotenv()


class OllamaStockAdvisor:
    """
    AI-powered stock advisor using Ollama for local LLM inference
    """

    def __init__(self, model: str = None, host: str = None):
        """
        Initialize the Ollama Stock Advisor

        Args:
            model: Ollama model name (e.g., 'llama3.2', 'mistral', 'gemma2')
            host: Ollama host URL (default: http://localhost:11434)
        """
        if not OLLAMA_AVAILABLE:
            raise ImportError("Ollama package not installed. Install with: pip install ollama")

        self.model = model or os.getenv('OLLAMA_MODEL', 'llama3.2')
        self.host = host or os.getenv('OLLAMA_HOST', 'http://localhost:11434')
        self.client = ollama.Client(host=self.host)

    def is_available(self) -> bool:
        """Check if Ollama is available and responsive"""
        try:
            self.client.list()
            return True
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """List available Ollama models"""
        try:
            models = self.client.list()
            return [model['name'] for model in models.get('models', [])]
        except Exception as e:
            return []

    def analyze_stock(self, stock_data: Dict[str, Any]) -> str:
        """
        Analyze stock data and provide AI-powered insights

        Args:
            stock_data: Dictionary containing stock information including:
                - symbol: Stock ticker symbol
                - current_price: Current stock price
                - rsi: RSI value
                - macd: MACD indicator values
                - bollinger: Bollinger Bands data
                - signal: Trading signal (Buy/Sell/Hold)
                - change_percent: Price change percentage
                - volume: Trading volume

        Returns:
            AI-generated analysis and insights
        """
        prompt = self._create_analysis_prompt(stock_data)

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'system',
                        'content': 'You are an expert stock market analyst specializing in Indian markets. Provide clear, concise, and actionable insights based on technical analysis data.'
                    },
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"Error generating analysis: {str(e)}"

    def get_trading_recommendation(self, stock_data: Dict[str, Any]) -> str:
        """
        Get AI-powered trading recommendation with detailed reasoning

        Args:
            stock_data: Stock data dictionary

        Returns:
            Detailed trading recommendation
        """
        prompt = f"""Based on the following technical analysis data for {stock_data.get('symbol', 'Unknown')}:

Current Price: ₹{stock_data.get('current_price', 'N/A')}
RSI: {stock_data.get('rsi', 'N/A')}
MACD: {stock_data.get('macd', 'N/A')}
Signal: {stock_data.get('signal', 'N/A')}
Price Change: {stock_data.get('change_percent', 'N/A')}%

Provide a clear trading recommendation (BUY/HOLD/SELL) with:
1. Your recommendation and confidence level
2. Key technical factors supporting your view
3. Risk considerations
4. Suggested entry/exit points if applicable

Keep the response concise and actionable."""

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'system',
                        'content': 'You are a professional trading advisor. Provide clear, risk-aware recommendations.'
                    },
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"Error generating recommendation: {str(e)}"

    def explain_indicators(self, indicators: Dict[str, Any]) -> str:
        """
        Explain technical indicators in plain language

        Args:
            indicators: Dictionary of technical indicators

        Returns:
            Plain language explanation
        """
        prompt = f"""Explain the following technical indicators in simple terms for {indicators.get('symbol', 'this stock')}:

RSI (Relative Strength Index): {indicators.get('rsi', 'N/A')}
MACD: {indicators.get('macd', 'N/A')}
Bollinger Bands: {indicators.get('bollinger', 'N/A')}

For each indicator:
1. What it means in simple terms
2. What the current value indicates
3. What traders should watch for

Keep it brief and beginner-friendly."""

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'system',
                        'content': 'You are a patient teacher explaining stock trading concepts to beginners.'
                    },
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"Error explaining indicators: {str(e)}"

    def answer_question(self, question: str, context: Dict[str, Any] = None) -> str:
        """
        Answer natural language questions about stocks

        Args:
            question: User's question
            context: Optional context (stock data, market info)

        Returns:
            AI-generated answer
        """
        context_str = ""
        if context:
            context_str = f"\n\nContext:\n{json.dumps(context, indent=2)}"

        prompt = f"{question}{context_str}"

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'system',
                        'content': 'You are a knowledgeable stock market expert specializing in Indian markets. Answer questions clearly and accurately.'
                    },
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"Error answering question: {str(e)}"

    def generate_market_summary(self, sector_data: List[Dict[str, Any]]) -> str:
        """
        Generate a market summary from sector performance data

        Args:
            sector_data: List of sector performance dictionaries

        Returns:
            Market summary and insights
        """
        prompt = f"""Analyze the following sector performance data for Indian stock market:

{json.dumps(sector_data, indent=2)}

Provide a brief market summary including:
1. Overall market sentiment
2. Top performing sectors and why
3. Sectors to watch
4. Key observations

Keep it concise (3-4 paragraphs)."""

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'system',
                        'content': 'You are a market analyst providing daily market summaries for Indian stock market investors.'
                    },
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"Error generating summary: {str(e)}"

    def _create_analysis_prompt(self, stock_data: Dict[str, Any]) -> str:
        """Create a detailed prompt for stock analysis"""
        return f"""Analyze this stock based on the technical data:

Stock: {stock_data.get('symbol', 'Unknown')}
Current Price: ₹{stock_data.get('current_price', 'N/A')}
Price Change: {stock_data.get('change_percent', 'N/A')}%
Volume: {stock_data.get('volume', 'N/A')}

Technical Indicators:
- RSI: {stock_data.get('rsi', 'N/A')}
- MACD: {stock_data.get('macd', 'N/A')}
- Bollinger Bands: {stock_data.get('bollinger', 'N/A')}
- Current Signal: {stock_data.get('signal', 'N/A')}

Provide:
1. Overall assessment (2-3 sentences)
2. Key strengths and concerns
3. Short-term outlook

Be concise and actionable."""


def check_ollama_setup() -> Dict[str, Any]:
    """
    Check Ollama installation and configuration

    Returns:
        Dictionary with setup status information
    """
    status = {
        'installed': OLLAMA_AVAILABLE,
        'connected': False,
        'models': [],
        'recommended_model': 'llama3.2',
        'error': None
    }

    if not OLLAMA_AVAILABLE:
        status['error'] = 'Ollama package not installed'
        return status

    try:
        advisor = OllamaStockAdvisor()
        status['connected'] = advisor.is_available()
        if status['connected']:
            status['models'] = advisor.list_models()
        else:
            status['error'] = 'Cannot connect to Ollama server. Is it running?'
    except Exception as e:
        status['error'] = str(e)

    return status


# Example usage
if __name__ == "__main__":
    # Check setup
    setup_status = check_ollama_setup()
    print("Ollama Setup Status:")
    print(json.dumps(setup_status, indent=2))

    if setup_status['connected']:
        # Example stock data
        sample_data = {
            'symbol': 'RELIANCE.NS',
            'current_price': 2456.50,
            'rsi': 58.5,
            'macd': 'Positive',
            'bollinger': 'Middle Band',
            'signal': 'Hold',
            'change_percent': 1.2,
            'volume': 5000000
        }

        advisor = OllamaStockAdvisor()
        print("\n" + "="*60)
        print("Stock Analysis:")
        print("="*60)
        print(advisor.analyze_stock(sample_data))
