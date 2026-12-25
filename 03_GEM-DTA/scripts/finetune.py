from __future__ import annotations

import sys
from pathlib import Path

from _entrypoint import prepare_entrypoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.argv = [sys.argv[0], *prepare_entrypoint()]

from gem_dta.scripts.finetune import main


if __name__ == "__main__":
    main()
