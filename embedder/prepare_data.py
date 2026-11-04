"""Load cached interaction tensors, or create them from the downloaded CSV."""

import argparse
import logging
from pathlib import Path
import sys

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")

# Allow direct execution from any working directory.
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from embedder.data_utils import csv_to_tensor


def load_config(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Path]:
    """Read YAML paths, resolving relative values from the repository root."""
    with Path(config_path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must contain a mapping.")

    paths = {}
    for key in ("csv_path", "cache_path"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Configuration requires a nonempty '{key}' path.")
        path = Path(value).expanduser()
        paths[key] = path if path.is_absolute() else PROJECT_ROOT / path
    return paths


def load_or_create_data(
    csv_path: str | Path,
    cache_path: str | Path,
    *,
    logger: logging.Logger | None = None,
) -> dict[str, torch.Tensor | list[str | None]]:
    """Prefer the existing CPU tensor cache; otherwise convert and save the CSV."""
    csv_path = Path(csv_path)
    cache_path = Path(cache_path)
    log = logger.info if logger is not None else print

    if cache_path.is_file():
        log(f"Loading tensor cache: {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}. "
            "Run 'bash scripts/download_beauty.sh' from the repository root first."
        )

    log(f"Converting CSV: {csv_path}")
    data = csv_to_tensor(csv_path, cache_path)
    log(f"Saved tensor cache: {cache_path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    data = load_or_create_data(config["csv_path"], config["cache_path"])
    print(
        f"Users: {len(data['user_mapping']) - 1:,}, "
        f"items: {len(data['item_mapping']) - 1:,}, "
        f"interactions: {len(data['user_indices']):,}"
    )


if __name__ == "__main__":
    main()
