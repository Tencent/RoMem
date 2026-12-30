import torch

from romem.embedding_model.base import make_cache_embed


def test_repeated_cache_misses_preserve_batch_order(tmp_path):
    calls = []

    def encode(prompts):
        calls.append(prompts)
        return torch.tensor([[len(p)] for p in prompts], dtype=torch.float32)

    cached = make_cache_embed(encode, str(tmp_path / "cache.db"), "cpu")
    assert cached(prompts=["a", "bb", "a"]).tolist() == [[1], [2], [1]]
    assert cached(prompts=["ccc", "a", "ccc"]).tolist() == [[3], [1], [3]]
    assert cached(prompts=["bb", "ccc"]).tolist() == [[2], [3]]
    assert calls == [["a", "bb"], ["ccc"]]
