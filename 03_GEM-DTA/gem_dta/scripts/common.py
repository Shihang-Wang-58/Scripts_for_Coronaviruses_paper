from __future__ import annotations

from pathlib import Path
from typing import Any
import os

import torch

from gem_dta.data import build_dataloaders
from gem_dta.losses import LossConfig
from gem_dta.models import GEMDTA, GEMDTAConfig
from gem_dta.trainers import GEMDTATrainer, TrainConfig
from gem_dta.utils.io import ensure_dir
from gem_dta.utils.seed import seed_everything


def make_device(cfg: dict[str, Any]) -> torch.device:
    requested = cfg.get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def normalize_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    project_root = Path(cfg.get("_project_root", ".")).resolve()
    data_cfg = cfg.get("data", {})
    for key in [
        "path",
        "mol_feature_root",
        "prot_feature_root",
        "pocket_mask_root",
        "compound_feature_store",
    ]:
        value = data_cfg.get(key)
        if value and not Path(value).is_absolute():
            data_cfg[key] = str(project_root / value)
    output_root = Path(cfg.get("output_root", "outputs"))
    if not output_root.is_absolute():
        cfg["output_root"] = str(project_root / output_root)
    ft_cfg = cfg.get("finetune", {})
    ckpt = ft_cfg.get("pretrained_checkpoint")
    if ckpt and not Path(ckpt).is_absolute():
        ft_cfg["pretrained_checkpoint"] = str(project_root / ckpt)
    return cfg


def build_model(cfg: dict[str, Any]) -> GEMDTA:
    model_cfg = {**cfg.get("model", {}), **cfg.get("ablations", {})}
    return GEMDTA(GEMDTAConfig.from_dict(model_cfg))


def build_optimizer(model: torch.nn.Module, cfg: dict[str, Any], stage: str) -> torch.optim.Optimizer:
    train_cfg = cfg.get("train", {})
    lr_key = "lr_finetune" if stage == "finetune" else "lr_pretrain"
    lr = float(train_cfg.get("lr", train_cfg.get(lr_key, 1e-4)))
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )


def freeze_for_finetune(model: torch.nn.Module, cfg: dict[str, Any]) -> None:
    if not cfg.get("finetune", {}).get("freeze_backbone", True):
        return
    trainable_tokens = cfg.get("finetune", {}).get(
        "trainable_modules",
        ["cross_blocks", "fusion", "pocket_attention", "affinity_head", "uncertainty_head", "projection_head"],
    )
    for name, param in model.named_parameters():
        param.requires_grad = any(token in name for token in trainable_tokens)


def load_checkpoint_if_needed(model: torch.nn.Module, cfg: dict[str, Any], device: torch.device, stage: str) -> None:
    if stage != "finetune":
        return
    ckpt_path = cfg.get("finetune", {}).get("pretrained_checkpoint")
    if not ckpt_path:
        return
    ckpt = torch.load(ckpt_path, weights_only=True, map_location=device)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state, strict=True)


def train_from_config(cfg: dict[str, Any], stage: str) -> dict[str, float]:
    cfg = normalize_paths(cfg)
    seed_everything(int(cfg.get("seed", 42)))
    device = make_device(cfg)
    loaders, _, data_info = build_dataloaders(cfg["data"], int(cfg.get("seed", 42)))
    if "train" not in loaders:
        raise ValueError("No train split was built.")
    cfg.setdefault("model", {})
    if str(cfg["model"].get("mol_dim", "auto")).lower() == "auto":
        cfg["model"]["mol_dim"] = int(data_info["mol_dim"])
    if str(cfg["model"].get("prot_dim", "auto")).lower() == "auto":
        cfg["model"]["prot_dim"] = int(data_info["prot_dim"])
    split_sizes = ", ".join(f"{split}={size}" for split, size in data_info.get("split_sizes", {}).items())
    train_batches = len(loaders["train"]) if "train" in loaders else 0
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        gpu_summary = f"{device} ({gpu_name})"
    else:
        gpu_summary = str(device)
    print(
        f"Resolved device={gpu_summary} | visible_gpus={visible_devices} | "
        f"mol_dim={cfg['model']['mol_dim']} | prot_dim={cfg['model']['prot_dim']} | "
        f"split_sizes: {split_sizes} | train_batches_per_epoch={train_batches}"
    )
    model = build_model(cfg).to(device)
    load_checkpoint_if_needed(model, cfg, device, stage)
    if stage == "finetune":
        freeze_for_finetune(model, cfg)
    optimizer = build_optimizer(model, cfg, stage)
    train_cfg_data = dict(cfg.get("train", {}))
    train_cfg_data["output_dir"] = str(resolve_output_dir(cfg, stage))
    trainer = GEMDTATrainer(
        model=model,
        optimizer=optimizer,
        train_cfg=TrainConfig.from_dict(train_cfg_data),
        loss_cfg=LossConfig.from_dict({**cfg.get("loss", {}), **cfg.get("ablations", {})}),
        stage=stage,
        device=device,
        config=cfg,
    )
    return trainer.fit(loaders)


def resolve_output_dir(cfg: dict[str, Any], stage: str) -> Path:
    output_root = Path(cfg.get("output_root", "outputs"))
    run_name = cfg.get("run_name", stage)
    return ensure_dir(output_root / run_name)
