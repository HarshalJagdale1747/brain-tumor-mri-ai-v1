"""Lightweight lazy model loader with external storage support for Render Free deployment.

Supports loading trained .keras models from:
  - Local filesystem (models/<model_key>/best_model/model.keras)
  - Google Drive downloadable file URLs
  - Hugging Face Hub direct resolve URLs
  - GitHub Releases asset URLs
  - Generic HTTPS object storage URLs

Configured via environment variables (never hardcode credentials):
  MODEL_STORAGE_PROVIDER = local | gdrive | huggingface | github_releases | http
  MODEL_STORAGE_URL      = base URL or JSON map of {"mobilenetv2": "https://..."}
  MODEL_VERSION          = v1
  MODEL_CHECKPOINT_PATH  = optional explicit local path override
"""
import json
import os
import re
from pathlib import Path
from typing import Dict, Optional
import requests

from shared.config import (
    MODEL_CHECKPOINT_PATH,
    MODEL_REGISTRY,
    MODEL_STORAGE_PROVIDER,
    MODEL_STORAGE_URL,
    MODELS_DIR,
)


class ModelManager:
    """Caches at most one active model in RAM at a time to stay inside Render Free 512MB RAM."""

    def __init__(self, models_dir: Path = MODELS_DIR, max_cached: int = 1):
        self.models_dir = Path(models_dir)
        self.max_cached = max_cached
        self._cache: Dict[str, object] = {}
        self._url_map = self._parse_storage_urls(MODEL_STORAGE_URL)

    @staticmethod
    def _parse_storage_urls(raw: str) -> Dict[str, str]:
        raw = (raw or "").strip()
        if not raw:
            return {}
        if raw.startswith("{"):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {}
        # Base URL directory mode
        return {"__base__": raw.rstrip("/")}

    def local_model_path(self, model_key: str) -> Path:
        if MODEL_CHECKPOINT_PATH and Path(MODEL_CHECKPOINT_PATH).is_file():
            if len(self._url_map) == 0:
                return Path(MODEL_CHECKPOINT_PATH)
        best_path = self.models_dir / model_key / "best_model" / "model.keras"
        if best_path.exists():
            return best_path
        flat_path = self.models_dir / MODEL_REGISTRY[model_key]["filename"]
        return flat_path if flat_path.exists() else best_path

    def _download_from_external(self, model_key: str, dest: Path) -> bool:
        url = self._url_map.get(model_key)
        if not url and "__base__" in self._url_map:
            url = f"{self._url_map['__base__']}/{MODEL_REGISTRY[model_key]['filename']}"
        if not url:
            return False

        # Convert standard Google Drive share links to direct download links
        if MODEL_STORAGE_PROVIDER == "gdrive" or "drive.google.com" in url:
            m = re.search(r"/d/([a-zA-Z0-9_-]+)", url)
            if m:
                url = f"https://drive.google.com/uc?export=download&id={m.group(1)}"

        dest.parent.mkdir(parents=True, exist_ok=True)
        headers = {}
        hf_token = os.getenv("HF_TOKEN")
        if hf_token and "huggingface.co" in url:
            headers["Authorization"] = f"Bearer {hf_token}"

        with requests.get(url, headers=headers, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return dest.exists() and dest.stat().st_size > 0

    def is_available(self, model_key: str) -> bool:
        if model_key not in MODEL_REGISTRY:
            return False
        if self.local_model_path(model_key).exists():
            return True
        return bool(self._url_map.get(model_key) or self._url_map.get("__base__"))

    def get_model(self, model_key: str):
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key: {model_key}")
        if model_key in self._cache:
            return self._cache[model_key]

        path = self.local_model_path(model_key)
        if not path.exists():
            downloaded = self._download_from_external(model_key, path)
            if not downloaded:
                raise FileNotFoundError(
                    f"Trained weights for '{MODEL_REGISTRY[model_key]['display_name']}' not found at {path}. "
                    f"Train locally/Colab via training/train.py or configure MODEL_STORAGE_URL."
                )

        import tensorflow as tf  # Lazy import keeps startup fast and memory low

        if len(self._cache) >= self.max_cached:
            self._cache.clear()
            tf.keras.backend.clear_session()

        model = tf.keras.models.load_model(str(path), compile=False)
        self._cache[model_key] = model
        return model
