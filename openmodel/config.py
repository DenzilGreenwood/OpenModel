"""Configuration dataclasses and size presets for OpenModel v1.0."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Architecture configuration for OpenModelSLM."""

    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    d_ff: int = 1024
    expert_d_ff: int = 512
    max_seq_len: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    domains: tuple[str, ...] = ("public", "medical", "financial", "legal")
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not self.domains or self.domains[0] != "public":
            raise ValueError("domains[0] must be 'public' as the shared foundation domain")
        if len(set(self.domains)) != len(self.domains):
            raise ValueError(f"Duplicate domains in {self.domains}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["domains"] = list(self.domains)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        d = dict(data)
        if "domains" in d:
            d["domains"] = tuple(d["domains"])
        return cls(**d)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> ModelConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


MODEL_PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(
        vocab_size=2048,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        expert_d_ff=128,
        max_seq_len=256,
    ),
    "slm-35m": ModelConfig(
        vocab_size=16384,
        d_model=384,
        n_layers=8,
        n_heads=6,
        d_ff=1024,
        expert_d_ff=512,
        max_seq_len=512,
    ),
    "slm-50m": ModelConfig(
        vocab_size=16384,
        d_model=448,
        n_layers=10,
        n_heads=7,
        d_ff=1152,
        expert_d_ff=576,
        max_seq_len=512,
    ),
    "slm-100m": ModelConfig(
        vocab_size=16384,
        d_model=640,
        n_layers=12,
        n_heads=10,
        d_ff=1408,
        expert_d_ff=640,
        max_seq_len=512,
    ),
    "slm-250m": ModelConfig(
        vocab_size=16384,
        d_model=896,
        n_layers=16,
        n_heads=14,
        d_ff=1920,
        expert_d_ff=832,
        max_seq_len=512,
    ),
    "slm-500m": ModelConfig(
        vocab_size=16384,
        d_model=1152,
        n_layers=20,
        n_heads=18,
        d_ff=2560,
        expert_d_ff=1024,
        max_seq_len=512,
    ),
    "slm-1b": ModelConfig(
        vocab_size=16384,
        d_model=1536,
        n_layers=24,
        n_heads=24,
        d_ff=3328,
        expert_d_ff=1280,
        max_seq_len=512,
    ),
}


@dataclass
class TrainingConfig:
    """Training hyperparameters and governance execution configuration."""

    device: str = "cuda"
    dtype: str = "bfloat16"
    batch_size: int = 8
    grad_accum_steps: int = 1
    seq_len: int = 512
    lr_public: float = 3e-4
    lr_expert: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    public_steps: int = 200
    expert_steps_per_domain: int = 50
    warmup_steps: int = 0
    audit_every: int = 25
    output_dir: str = "checkpoints/openmodel-35m"
    seed: int = 42
    allow_public_to_expert: bool = False
    log_every: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
