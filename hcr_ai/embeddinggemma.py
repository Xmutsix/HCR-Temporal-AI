"""Local EmbeddingGemma 2 image encoder (text+vision, audio disabled)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "embeddinggemma-2"

class EmbeddingGemmaImageEncoder:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, device=None):
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_absolute():
            self.model_dir = ROOT / self.model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.dtype = None

    def load(self):
        if self.model is not None:
            return self
        required = ("config.json", "model.safetensors", "modules.json")
        missing = [name for name in required if not (self.model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"EmbeddingGemma 2 is not downloaded in {self.model_dir}. "
                "Run DOWNLOAD_EMBEDDINGGEMMA.bat first. Missing: " + ", ".join(missing)
            )
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install optional image embedding dependencies with INSTALL_EMBEDDINGGEMMA.bat"
            ) from exc

        self.dtype = (torch.bfloat16 if self.device.startswith("cuda")
                      and torch.cuda.is_bf16_supported() else torch.float32)
        self.model = SentenceTransformer(
            str(self.model_dir),
            device=self.device,
            model_kwargs={
                "torch_dtype": self.dtype,
                "local_files_only": True,
            },
            config_kwargs={"audio_config": None},
        )
        self.model.eval()
        return self

    @torch.inference_mode()
    def encode_image(self, image):
        self.load()
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL image or RGB numpy array")
        image = image.convert("RGB")
        result = self.model.encode(
            {"image": image},
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vector = np.asarray(result, dtype=np.float32).reshape(-1)
        if vector.shape != (768,) or not np.isfinite(vector).all():
            raise RuntimeError(
                f"Invalid EmbeddingGemma 2 vector: shape={vector.shape}, "
                f"finite={np.isfinite(vector).all()}"
            )
        return vector

    def similarity(self, image, reference):
        current = self.encode_image(image)
        ref = np.asarray(reference, dtype=np.float32).reshape(-1).copy()
        if ref.shape != (768,) or not np.isfinite(ref).all():
            raise ValueError("Reference embedding must be a finite 768-dimensional vector.")
        # encode_image normalizes output; normalize saved references defensively.
        ref /= max(float(np.linalg.norm(ref)), 1e-12)
        return float(np.clip(np.dot(current, ref), -1.0, 1.0))
