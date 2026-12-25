from __future__ import annotations

import argparse

from gem_dta.scripts.common import train_from_config
from gem_dta.utils.config import load_config_with_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain GEM-DTA on generic DTA data.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--override", nargs="*", default=None, help="Dotlist overrides, e.g. train.epochs=5")
    args = parser.parse_args()
    cfg = load_config_with_overrides(args.config, args.override)
    metrics = train_from_config(cfg, stage="pretrain")
    print("Final metrics:", metrics)


if __name__ == "__main__":
    main()
