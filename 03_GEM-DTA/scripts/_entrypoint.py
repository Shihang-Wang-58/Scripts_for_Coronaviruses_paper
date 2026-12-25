from __future__ import annotations

import os
import sys


def prepare_entrypoint(argv: list[str] | None = None) -> list[str]:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    cleaned: list[str] = []
    gpu_spec: str | None = None
    idx = 0
    while idx < len(raw_args):
        arg = raw_args[idx]
        if arg in {"--gpus", "--gpu"}:
            if idx + 1 >= len(raw_args):
                raise SystemExit(f"{arg} requires a value, e.g. --gpus 0 or --gpus 3")
            gpu_spec = raw_args[idx + 1].strip()
            idx += 2
            continue
        if arg.startswith("--gpus=") or arg.startswith("--gpu="):
            gpu_spec = arg.split("=", 1)[1].strip()
            idx += 1
            continue
        cleaned.append(arg)
        idx += 1
    if gpu_spec:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_spec
        print(f"Configured CUDA_VISIBLE_DEVICES={gpu_spec}")
    return cleaned
