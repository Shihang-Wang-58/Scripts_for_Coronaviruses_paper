from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_toy_data import make_toy_data
from gem_dta.scripts.common import train_from_config
from gem_dta.utils.config import load_config


def main() -> None:
    make_toy_data(PROJECT_ROOT / "outputs" / "toy_data")
    cfg = load_config(PROJECT_ROOT / "configs" / "toy.yaml")
    cfg["output_root"] = str(PROJECT_ROOT / "outputs")
    cfg["data"]["path"] = str(PROJECT_ROOT / "outputs" / "toy_data" / "toy.csv")
    metrics = train_from_config(cfg, stage="pretrain")
    print("Toy run metrics:", metrics)


if __name__ == "__main__":
    main()
