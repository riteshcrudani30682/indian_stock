"""
Model Scanner Module
Scans local directories for GGUF model files
"""

import os
from pathlib import Path
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelScanner:
    """Scans and manages local GGUF model files"""

    def __init__(self, search_paths: List[str] = None):
        """
        Initialize the model scanner

        Args:
            search_paths: List of directories to search for GGUF files
                         If None, will search common locations
        """
        self.search_paths = search_paths or self._get_default_search_paths()

    def _get_default_search_paths(self) -> List[str]:
        """Get default search paths for GGUF models"""
        home = str(Path.home())
        default_paths = [
            os.path.join(home, "models"),
            os.path.join(home, ".cache", "huggingface", "hub"),
            os.path.join(home, "Downloads"),
            os.getcwd(),  # Current directory
        ]

        # Filter only existing paths
        return [path for path in default_paths if os.path.exists(path)]

    def scan_for_models(self, additional_paths: List[str] = None) -> List[Dict[str, str]]:
        """
        Scan for GGUF model files

        Args:
            additional_paths: Additional directories to search

        Returns:
            List of dictionaries containing model information
        """
        models = []
        search_paths = self.search_paths.copy()

        if additional_paths:
            search_paths.extend([p for p in additional_paths if os.path.exists(p)])

        logger.info(f"Scanning for GGUF models in {len(search_paths)} directories...")

        for search_path in search_paths:
            try:
                models.extend(self._scan_directory(search_path))
            except Exception as e:
                logger.warning(f"Error scanning {search_path}: {e}")

        # Remove duplicates based on file path
        unique_models = {model['path']: model for model in models}
        models_list = list(unique_models.values())

        logger.info(f"Found {len(models_list)} GGUF model(s)")
        return models_list

    def _scan_directory(self, directory: str) -> List[Dict[str, str]]:
        """
        Recursively scan a directory for GGUF files

        Args:
            directory: Directory to scan

        Returns:
            List of model information dictionaries
        """
        models = []

        try:
            for root, dirs, files in os.walk(directory):
                # Skip hidden directories and common cache directories
                dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'node_modules']]

                for file in files:
                    if file.lower().endswith('.gguf'):
                        file_path = os.path.join(root, file)
                        try:
                            file_size = os.path.getsize(file_path)
                            models.append({
                                'name': file,
                                'path': file_path,
                                'size': file_size,
                                'size_mb': round(file_size / (1024 * 1024), 2),
                                'directory': root
                            })
                            logger.info(f"Found model: {file} ({round(file_size / (1024 * 1024), 2)} MB)")
                        except Exception as e:
                            logger.warning(f"Error processing {file_path}: {e}")
        except PermissionError:
            logger.warning(f"Permission denied accessing {directory}")
        except Exception as e:
            logger.error(f"Error scanning directory {directory}: {e}")

        return models

    def add_search_path(self, path: str):
        """Add a new search path"""
        if os.path.exists(path) and path not in self.search_paths:
            self.search_paths.append(path)
            logger.info(f"Added search path: {path}")
        else:
            logger.warning(f"Path does not exist or already added: {path}")

    def get_model_info(self, model_path: str) -> Dict[str, str]:
        """
        Get detailed information about a specific model

        Args:
            model_path: Path to the model file

        Returns:
            Dictionary with model information
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        if not model_path.lower().endswith('.gguf'):
            raise ValueError(f"Not a GGUF file: {model_path}")

        file_size = os.path.getsize(model_path)

        return {
            'name': os.path.basename(model_path),
            'path': model_path,
            'size': file_size,
            'size_mb': round(file_size / (1024 * 1024), 2),
            'size_gb': round(file_size / (1024 * 1024 * 1024), 2),
            'directory': os.path.dirname(model_path),
            'exists': True
        }


def main():
    """Test the model scanner"""
    scanner = ModelScanner()
    models = scanner.scan_for_models()

    print(f"\nFound {len(models)} GGUF model(s):")
    for i, model in enumerate(models, 1):
        print(f"\n{i}. {model['name']}")
        print(f"   Path: {model['path']}")
        print(f"   Size: {model['size_mb']} MB")


if __name__ == "__main__":
    main()
