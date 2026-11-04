"""Load and validate trainer settings from the YAML configuration."""

from dataclasses import dataclass, fields
import math
from pathlib import Path

import yaml

from .prepare_data import DEFAULT_CONFIG, PROJECT_ROOT

EVAL_KS = (10, 20, 50, 100)


@dataclass(frozen=True)
class TrainerConfig:
    csv_path: Path
    cache_path: Path
    output_dir: Path
    epochs: int
    monitor_metric: str
    patience: int
    min_delta: float
    batch_size: int
    max_len: int
    hidden_dim: int
    num_blocks: int
    num_heads: int
    dropout: float
    num_negatives: int
    lr: float
    embedding_reg_weight: float
    grad_clip: float
    num_workers: int
    seed: int
    device: str
    item_chunk_size: int
    log_every: int


def load_trainer_config(config_path: str | Path = DEFAULT_CONFIG) -> TrainerConfig:
    """Require every setting in YAML; resolve paths from the repository root."""
    with Path(config_path).expanduser().open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    if not isinstance(values, dict) or any(not isinstance(key, str) for key in values):
        raise ValueError("The YAML configuration must contain a mapping with string keys.")
    required = {field.name for field in fields(TrainerConfig)}
    missing = required - values.keys()
    unknown = values.keys() - required
    if missing:
        raise ValueError(f"Missing trainer settings: {', '.join(sorted(missing))}.")
    if unknown:
        raise ValueError(f"Unknown trainer settings: {', '.join(sorted(unknown))}.")

    for name in ("csv_path", "cache_path", "output_dir"):
        value = values[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'{name}' must be a nonempty path string.")
        path = Path(value).expanduser()
        values[name] = path if path.is_absolute() else PROJECT_ROOT / path

    for name in (
        "epochs", "patience", "batch_size", "max_len", "hidden_dim", "num_blocks",
        "num_heads", "num_negatives", "num_workers", "seed", "item_chunk_size", "log_every",
    ):
        minimum = 0 if name in {"patience", "num_workers", "seed", "log_every"} else 1
        if type(values[name]) is not int or values[name] < minimum:
            raise ValueError(f"'{name}' must be an integer >= {minimum}.")

    for name in ("min_delta", "dropout", "lr", "embedding_reg_weight", "grad_clip"):
        value = values[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"'{name}' must be a finite nonnegative number.")
        values[name] = float(value)
    if values["lr"] == 0:
        raise ValueError("'lr' must be positive.")
    if values["dropout"] >= 1:
        raise ValueError("'dropout' must be in [0, 1).")
    if values["hidden_dim"] % values["num_heads"]:
        raise ValueError("'hidden_dim' must be divisible by 'num_heads'.")
    if not isinstance(values["device"], str) or not values["device"].strip():
        raise ValueError("'device' must be a nonempty device string (auto, cpu, cuda, or cuda:N).")
    metrics = {f"{name}@{k}" for name in ("Recall", "NDCG", "HR") for k in EVAL_KS}
    if not isinstance(values["monitor_metric"], str) or values["monitor_metric"] not in metrics:
        raise ValueError(f"'monitor_metric' must be one of: {', '.join(sorted(metrics))}.")
    return TrainerConfig(**values)
