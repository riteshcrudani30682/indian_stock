"""
LLM Handler Module
Handles loading and inference with GGUF models using llama-cpp-python
"""

import logging
from typing import Iterator, Optional, Dict, Any
from llama_cpp import Llama

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMHandler:
    """Handles GGUF model loading and text generation"""

    def __init__(self, model_path: str = None, **model_params):
        """
        Initialize the LLM handler

        Args:
            model_path: Path to the GGUF model file
            **model_params: Additional parameters for model initialization
                n_ctx: Context window size (default: 2048)
                n_threads: Number of threads (default: 4)
                n_gpu_layers: Number of layers to offload to GPU (default: 0)
        """
        self.model_path = model_path
        self.model = None
        self.model_params = {
            'n_ctx': model_params.get('n_ctx', 2048),
            'n_threads': model_params.get('n_threads', 4),
            'n_gpu_layers': model_params.get('n_gpu_layers', 0),
            'verbose': model_params.get('verbose', False)
        }

        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str, **override_params):
        """
        Load a GGUF model

        Args:
            model_path: Path to the GGUF model file
            **override_params: Override default model parameters
        """
        try:
            logger.info(f"Loading model from: {model_path}")

            # Merge override params with default params
            params = self.model_params.copy()
            params.update(override_params)

            self.model = Llama(
                model_path=model_path,
                n_ctx=params['n_ctx'],
                n_threads=params['n_threads'],
                n_gpu_layers=params['n_gpu_layers'],
                verbose=params['verbose']
            )

            self.model_path = model_path
            logger.info("Model loaded successfully!")
            return True

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.model = None
            raise

    def unload_model(self):
        """Unload the current model to free memory"""
        if self.model:
            del self.model
            self.model = None
            logger.info("Model unloaded")

    def is_loaded(self) -> bool:
        """Check if a model is currently loaded"""
        return self.model is not None

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        stop: list = None,
        stream: bool = False
    ) -> str | Iterator[str]:
        """
        Generate text from a prompt

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 to 1.0)
            top_p: Top-p sampling
            top_k: Top-k sampling
            repeat_penalty: Penalty for repeating tokens
            stop: List of stop sequences
            stream: Whether to stream the response

        Returns:
            Generated text (string if not streaming, iterator if streaming)
        """
        if not self.is_loaded():
            raise RuntimeError("No model is loaded. Please load a model first.")

        try:
            if stop is None:
                stop = ["</s>", "<|endoftext|>", "<|im_end|>"]

            if stream:
                return self._generate_stream(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repeat_penalty=repeat_penalty,
                    stop=stop
                )
            else:
                output = self.model(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repeat_penalty=repeat_penalty,
                    stop=stop,
                    echo=False
                )
                return output['choices'][0]['text']

        except Exception as e:
            logger.error(f"Error generating text: {e}")
            raise

    def _generate_stream(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repeat_penalty: float,
        stop: list
    ) -> Iterator[str]:
        """
        Stream generation (internal method)

        Yields:
            Generated text chunks
        """
        output = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            stop=stop,
            stream=True,
            echo=False
        )

        for chunk in output:
            if 'choices' in chunk and len(chunk['choices']) > 0:
                text = chunk['choices'][0].get('text', '')
                if text:
                    yield text

    def chat(
        self,
        messages: list,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stream: bool = False
    ) -> str | Iterator[str]:
        """
        Chat completion (converts messages to prompt format)

        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            stream: Whether to stream the response

        Returns:
            Generated response
        """
        # Convert messages to prompt format
        prompt = self._format_chat_prompt(messages)

        return self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream
        )

    def _format_chat_prompt(self, messages: list) -> str:
        """
        Format chat messages into a prompt
        Uses a common chat template format

        Args:
            messages: List of message dictionaries

        Returns:
            Formatted prompt string
        """
        prompt = ""

        for message in messages:
            role = message.get('role', 'user')
            content = message.get('content', '')

            if role == 'system':
                prompt += f"System: {content}\n\n"
            elif role == 'user':
                prompt += f"User: {content}\n\n"
            elif role == 'assistant':
                prompt += f"Assistant: {content}\n\n"

        # Add the assistant prompt to trigger response
        prompt += "Assistant: "

        return prompt

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model

        Returns:
            Dictionary with model information
        """
        if not self.is_loaded():
            return {"loaded": False, "model_path": None}

        return {
            "loaded": True,
            "model_path": self.model_path,
            "context_size": self.model_params['n_ctx'],
            "threads": self.model_params['n_threads'],
            "gpu_layers": self.model_params['n_gpu_layers']
        }


def main():
    """Test the LLM handler"""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python llm_handler.py <path_to_gguf_model>")
        return

    model_path = sys.argv[1]

    print(f"Loading model from: {model_path}")
    handler = LLMHandler(model_path)

    print("\nModel info:", handler.get_model_info())

    # Test generation
    prompt = "What is the capital of France?"
    print(f"\nPrompt: {prompt}")
    print("Response: ", end="", flush=True)

    for chunk in handler.generate(prompt, max_tokens=100, stream=True):
        print(chunk, end="", flush=True)

    print("\n")


if __name__ == "__main__":
    main()
