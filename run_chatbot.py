#!/usr/bin/env python3
"""
Local LLM Chatbot - Main Entry Point
Run this script to start the chatbot web interface
"""

import os
import sys
import subprocess
from pathlib import Path


def main():
    """Launch the chatbot Streamlit app"""
    # Get the directory containing this script
    script_dir = Path(__file__).parent.resolve()

    # Path to the chatbot UI
    chatbot_ui_path = script_dir / "chatbot" / "chatbot_ui.py"

    if not chatbot_ui_path.exists():
        print(f"Error: Chatbot UI not found at {chatbot_ui_path}")
        sys.exit(1)

    print("=" * 60)
    print("Local LLM Chatbot")
    print("=" * 60)
    print("\nStarting chatbot interface...")
    print(f"Opening at: http://localhost:8501")
    print("\nPress Ctrl+C to stop the server\n")
    print("=" * 60)

    # Change to the chatbot directory so imports work correctly
    os.chdir(script_dir / "chatbot")

    # Run Streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            str(chatbot_ui_path),
            "--server.headless", "true"
        ])
    except KeyboardInterrupt:
        print("\n\nShutting down chatbot...")
        sys.exit(0)
    except Exception as e:
        print(f"\nError running chatbot: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
