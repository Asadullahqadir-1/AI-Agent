import os
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class ModelManager:
    """Lightweight model manager for the backend. This is intentionally minimal and
    uses the `transformers` library when available. It stores models under a models_dir.
    """

    def __init__(self, models_dir: str = None):
        self.models_dir = os.path.abspath(models_dir or os.path.join(os.getcwd(), 'models'))
        os.makedirs(self.models_dir, exist_ok=True)
        # Mapping of model_name -> loaded model objects (tokenizer, model)
        self.loaded = {}
        # A small curated list of available HF models
        self.available = {
            "DialoGPT-medium": "microsoft/DialoGPT-medium",
            "DialoGPT-large": "microsoft/DialoGPT-large",
            "BlenderBot-400M": "facebook/blenderbot-400M-distill",
            "GPT-2 Medium": "gpt2-medium",
            "GPT-2 Large": "gpt2-large",
        }

    def local_path(self, name: str) -> str:
        """Where a model is stored. Refuses names such as "../other" that point outside the models folder."""
        path = os.path.abspath(os.path.join(self.models_dir, name))
        if not path.startswith(self.models_dir + os.sep):
            raise ValueError("Invalid model name")
        return path

    def get_available_models(self) -> List[str]:
        return list(self.available.keys())

    def get_local_models(self) -> List[str]:
        models = []
        for entry in os.listdir(self.models_dir):
            full = os.path.join(self.models_dir, entry)
            if os.path.isdir(full):
                models.append(entry)
        return models

    def download_model(self, name: str) -> Tuple[bool, str]:
        """Download from Hugging Face to the models directory. Returns (success, info)."""
        local_dir = self.local_path(name)
        try:
            repo_id = self.available.get(name, name)
            # Use snapshot_download when available to cache models
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
            return True, local_dir
        except Exception as e:
            logger.exception("Failed to download model %s", name)
            return False, str(e)

    def load_model(self, name: str) -> Tuple[bool, str]:
        """Load a model into memory (tokenizer + model)."""
        local_dir = self.local_path(name)
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            if not os.path.exists(local_dir):
                return False, f"Local model path not found: {local_dir}"

            tokenizer = AutoTokenizer.from_pretrained(local_dir)
            model = AutoModelForCausalLM.from_pretrained(local_dir)
            self.loaded[name] = {"tokenizer": tokenizer, "model": model}
            return True, f"Loaded {name}"
        except Exception as e:
            logger.exception("Failed to load model %s", name)
            return False, str(e)

    def generate(self, model_name: str, prompt: str, max_tokens: int = 128) -> str:
        """Run a simple generation with a loaded model."""
        if model_name not in self.loaded:
            raise RuntimeError("Model not loaded")

        tokenizer = self.loaded[model_name]['tokenizer']
        model = self.loaded[model_name]['model']

        inputs = tokenizer(prompt, return_tensors='pt')
        outputs = model.generate(**inputs, max_new_tokens=max_tokens)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text

    def generate_response(self, model_name: str, prompt: str, max_tokens: int = 128) -> str:
        """Safe wrapper around generation with input checks and automatic loading.

        - Caps max_tokens to 512
        - Truncates very long prompts
        - Attempts to load the model if not loaded but present locally
        """
        # Basic validation / sanitization
        if not isinstance(prompt, str) or len(prompt.strip()) == 0:
            raise ValueError("Prompt must be a non-empty string")

        # Enforce token limit
        max_tokens = int(max_tokens) if max_tokens is not None else 128
        if max_tokens <= 0:
            max_tokens = 128
        max_tokens = min(max_tokens, 512)

        # Truncate prompt to reasonable length (characters)
        if len(prompt) > 5000:
            prompt = prompt[:5000]

        # Auto-load model if available but not loaded
        if model_name not in self.loaded:
            local_path = self.local_path(model_name)
            if os.path.exists(local_path):
                ok, info = self.load_model(model_name)
                if not ok:
                    raise RuntimeError(f"Failed to load model: {info}")
            else:
                raise RuntimeError(f"Model '{model_name}' not found locally")

        # Delegate to lower-level generate
        return self.generate(model_name, prompt, max_tokens=max_tokens)
