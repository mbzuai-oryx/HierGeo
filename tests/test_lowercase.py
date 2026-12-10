import pytest

torch = pytest.importorskip("torch")
models = pytest.importorskip("hiergeo.models")


class _Batch(dict):
    def to(self, device):
        return self


class _Tokenizer:
    """Records the texts it receives; no vocabulary and no download."""

    def __init__(self):
        self.seen = []

    def __call__(self, texts, **kwargs):
        self.seen.append(list(texts))
        return _Batch(input_ids=torch.zeros((len(texts), 4), dtype=torch.long))


class _TextModel:
    def __call__(self, input_ids):
        class _Out:
            pooler_output = torch.ones((input_ids.shape[0], 3))

        return _Out()


class _Model:
    text_model = _TextModel()


def _encoder(lowercase_text):
    tokenizer = _Tokenizer()
    encoder = models.DualEncoder(
        kind="hf_siglip", model=_Model(), tokenizer=tokenizer, image_processor=None,
        device="cpu", image_size=512, max_text_length=64, lowercase_text=lowercase_text,
    )
    return encoder, tokenizer


def test_text_is_lowercased_only_when_requested():
    texts = ["Residential in Luanda, Angola", "a satellite image of Industrial"]

    encoder, tokenizer = _encoder(lowercase_text=True)
    out = encoder.encode_text(texts)
    assert tokenizer.seen == [[t.lower() for t in texts]]
    assert out.shape == (2, 3)

    encoder, tokenizer = _encoder(lowercase_text=False)
    encoder.encode_text(texts)
    assert tokenizer.seen == [texts]
    assert models.DualEncoder.__dataclass_fields__["lowercase_text"].default is False
