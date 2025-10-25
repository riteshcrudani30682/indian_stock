"""
Streamlit Chatbot UI
Web interface for the local LLM chatbot with GGUF support
"""

import streamlit as st
import os
from pathlib import Path
from model_scanner import ModelScanner
from llm_handler import LLMHandler


def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    if 'llm_handler' not in st.session_state:
        st.session_state.llm_handler = LLMHandler()

    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False

    if 'current_model_path' not in st.session_state:
        st.session_state.current_model_path = None

    if 'scanner' not in st.session_state:
        st.session_state.scanner = ModelScanner()

    if 'available_models' not in st.session_state:
        st.session_state.available_models = []


def scan_models(additional_path: str = None):
    """Scan for available GGUF models"""
    additional_paths = []
    if additional_path and os.path.exists(additional_path):
        additional_paths.append(additional_path)

    models = st.session_state.scanner.scan_for_models(additional_paths)
    st.session_state.available_models = models
    return models


def load_model(model_path: str, n_ctx: int, n_threads: int, n_gpu_layers: int):
    """Load a GGUF model"""
    try:
        with st.spinner(f"Loading model... This may take a moment."):
            st.session_state.llm_handler.load_model(
                model_path,
                n_ctx=n_ctx,
                n_threads=n_threads,
                n_gpu_layers=n_gpu_layers
            )
            st.session_state.model_loaded = True
            st.session_state.current_model_path = model_path
            st.success("Model loaded successfully!")
            return True
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.session_state.model_loaded = False
        return False


def sidebar_config():
    """Render sidebar configuration"""
    st.sidebar.title("Local LLM Chatbot")
    st.sidebar.markdown("---")

    # Model Selection Section
    st.sidebar.header("Model Selection")

    # Custom path input
    custom_path = st.sidebar.text_input(
        "Add custom search path:",
        placeholder="/path/to/models"
    )

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Scan Models", use_container_width=True):
            models = scan_models(custom_path if custom_path else None)
            if models:
                st.sidebar.success(f"Found {len(models)} model(s)")
            else:
                st.sidebar.warning("No models found")

    with col2:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Display available models
    if st.session_state.available_models:
        st.sidebar.subheader("Available Models")

        model_options = [
            f"{m['name']} ({m['size_mb']} MB)"
            for m in st.session_state.available_models
        ]

        selected_idx = st.sidebar.selectbox(
            "Select a model:",
            range(len(model_options)),
            format_func=lambda i: model_options[i]
        )

        selected_model = st.session_state.available_models[selected_idx]

        # Model info
        with st.sidebar.expander("Model Details"):
            st.text(f"Name: {selected_model['name']}")
            st.text(f"Size: {selected_model['size_mb']} MB")
            st.text(f"Path: {selected_model['path']}")

        # Model parameters
        st.sidebar.markdown("---")
        st.sidebar.subheader("Model Parameters")

        n_ctx = st.sidebar.slider(
            "Context Size",
            min_value=512,
            max_value=8192,
            value=2048,
            step=512,
            help="Maximum context window size"
        )

        n_threads = st.sidebar.slider(
            "CPU Threads",
            min_value=1,
            max_value=16,
            value=4,
            help="Number of CPU threads to use"
        )

        n_gpu_layers = st.sidebar.slider(
            "GPU Layers",
            min_value=0,
            max_value=100,
            value=0,
            help="Number of layers to offload to GPU (0 = CPU only)"
        )

        # Load model button
        if st.sidebar.button("Load Model", type="primary", use_container_width=True):
            load_model(
                selected_model['path'],
                n_ctx,
                n_threads,
                n_gpu_layers
            )

    else:
        st.sidebar.info("Click 'Scan Models' to find GGUF models")

    # Generation parameters
    if st.session_state.model_loaded:
        st.sidebar.markdown("---")
        st.sidebar.subheader("Generation Settings")

        temperature = st.sidebar.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help="Higher = more creative, Lower = more focused"
        )

        max_tokens = st.sidebar.slider(
            "Max Tokens",
            min_value=128,
            max_value=2048,
            value=512,
            step=128,
            help="Maximum length of response"
        )

        top_p = st.sidebar.slider(
            "Top P",
            min_value=0.0,
            max_value=1.0,
            value=0.9,
            step=0.05,
            help="Nucleus sampling threshold"
        )

        return {
            'temperature': temperature,
            'max_tokens': max_tokens,
            'top_p': top_p
        }

    return None


def main():
    """Main Streamlit app"""
    st.set_page_config(
        page_title="Local LLM Chatbot",
        page_icon="🤖",
        layout="wide"
    )

    initialize_session_state()

    # Sidebar configuration
    gen_params = sidebar_config()

    # Main chat interface
    st.title("🤖 Local LLM Chatbot")

    # Model status indicator
    if st.session_state.model_loaded:
        model_name = os.path.basename(st.session_state.current_model_path)
        st.success(f"Model loaded: {model_name}")
    else:
        st.warning("No model loaded. Please scan and load a model from the sidebar.")

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Type your message here...", disabled=not st.session_state.model_loaded):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            try:
                # Stream the response
                for chunk in st.session_state.llm_handler.generate(
                    prompt=prompt,
                    max_tokens=gen_params['max_tokens'],
                    temperature=gen_params['temperature'],
                    top_p=gen_params['top_p'],
                    stream=True
                ):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")

                message_placeholder.markdown(full_response)

            except Exception as e:
                st.error(f"Error generating response: {e}")
                full_response = f"Error: {e}"

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": full_response})

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.caption("Local LLM Chatbot with GGUF support")
    st.sidebar.caption("Built with Streamlit & llama-cpp-python")


if __name__ == "__main__":
    main()
