"""Model shape and size. Standard library only, so the sizes can be checked anywhere."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab: int = 8192
    d_model: int = 512
    n_layers: int = 14
    n_heads: int = 8
    ffn_hidden: int = 1344      # SwiGLU hidden size (3 matrices of d_model x ffn_hidden)
    ctx: int = 512
    rope_base: float = 10000.0
    tied: bool = True           # input embedding and output head share one matrix

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head size must be even (rotary embeddings)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)


def param_count(c: ModelConfig) -> int:
    """Exact parameter count of model.GPT for this config."""
    emb = c.vocab * c.d_model
    head = 0 if c.tied else c.vocab * c.d_model
    attn = 4 * c.d_model * c.d_model
    ffn = 3 * c.d_model * c.ffn_hidden
    norms = 2 * c.d_model
    return emb + head + c.n_layers * (attn + ffn + norms) + c.d_model


PRESETS = {
    "48m": ModelConfig(),                                                # about 47.9M
    "24m": ModelConfig(d_model=384, n_layers=12, n_heads=6, ffn_hidden=1024),
    "tiny": ModelConfig(vocab=512, d_model=64, n_layers=2, n_heads=2, ffn_hidden=128, ctx=64),  # tests only
    "12m": ModelConfig(d_model=288, n_layers=10, n_heads=4, ffn_hidden=768),
}
