import numpy as np
from PIL import Image

from hcr_ai.embeddinggemma import EmbeddingGemmaImageEncoder


class FakeModel:
    def encode(self, inputs, **kwargs):
        assert isinstance(inputs, dict)
        assert "image" in inputs
        assert isinstance(inputs["image"], Image.Image)
        assert kwargs["normalize_embeddings"] is True
        vector = np.zeros(768, dtype=np.float32)
        vector[0] = 1.0
        return vector


def test_encoder_converts_rgb_array_and_returns_768d_vector():
    encoder = EmbeddingGemmaImageEncoder(device="cpu")
    encoder.model = FakeModel()
    result = encoder.encode_image(np.zeros((24, 32, 3), dtype=np.uint8))
    assert result.shape == (768,)
    assert np.isfinite(result).all()
    assert result[0] == 1.0


def test_similarity_is_cosine_and_does_not_mutate_reference():
    encoder = EmbeddingGemmaImageEncoder(device="cpu")
    encoder.model = FakeModel()
    reference = np.zeros(768, dtype=np.float32)
    reference[0] = 4.0
    before = reference.copy()
    score = encoder.similarity(np.zeros((16, 16, 3), dtype=np.uint8), reference)
    assert abs(score - 1.0) < 1e-6
    assert np.array_equal(reference, before)
