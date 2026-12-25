from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from gem_dta.losses import LossConfig, compute_total_loss
from gem_dta.utils.io import ensure_dir
from gem_dta.utils.metrics import regression_metrics


@dataclass
class TrainConfig:
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 15
    mixed_precision: bool = True
    grad_accum_steps: int = 1
    output_dir: str = "outputs/run"
    rank_group_key: str = "target_id"
    save_predictions: bool = True
    show_progress: bool = True
    progress_update_steps: int = 50

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        valid = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


class GEMDTATrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_cfg: TrainConfig,
        loss_cfg: LossConfig,
        stage: str,
        device: torch.device,
        config: dict[str, Any],
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.train_cfg = train_cfg
        self.loss_cfg = loss_cfg
        self.stage = stage
        self.device = device
        self.config = config
        self.output_dir = ensure_dir(train_cfg.output_dir)
        self.use_amp = train_cfg.mixed_precision and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.best_rmse = float("inf")
        self.best_epoch = -1
        self.use_tqdm = train_cfg.show_progress and sys.stderr.isatty()

    def fit(self, loaders: dict[str, DataLoader]) -> dict[str, float]:
        if "val" not in loaders:
            raise ValueError("Model selection requires a separate validation split.")
        no_improve = 0
        history: list[dict[str, Any]] = []
        split_summaries = ", ".join(f"{split}={len(loader.dataset)}" for split, loader in loaders.items())
        print(
            f"Starting {self.stage} on device={self.device} | amp={self.use_amp} | "
            f"splits: {split_summaries} | train_batches={len(loaders['train'])}"
        )
        for epoch in range(1, self.train_cfg.epochs + 1):
            train_logs = self.train_one_epoch(loaders["train"], epoch=epoch)
            val_metrics = self.evaluate(loaders["val"], split="val", epoch=epoch)
            row = {"epoch": epoch, **train_logs, **{f"val_{k}": v for k, v in val_metrics.items()}}
            history.append(row)
            pd.DataFrame(history).to_csv(self.output_dir / "history.csv", index=False)
            print(
                f"Epoch {epoch:03d} | loss={train_logs['loss']:.4f} "
                f"val_rmse={val_metrics['rmse']:.4f} val_pearson={val_metrics['pearson']:.4f} "
                f"val_spearman={val_metrics['spearman']:.4f}"
            )
            if val_metrics["rmse"] < self.best_rmse:
                self.best_rmse = val_metrics["rmse"]
                self.best_epoch = epoch
                no_improve = 0
                self.save_checkpoint(epoch, val_metrics)
            else:
                no_improve += 1
                if no_improve >= self.train_cfg.patience:
                    print(f"Early stopping at epoch {epoch}. Best epoch: {self.best_epoch}.")
                    break

        best_path = self.output_dir / "best.ckpt"
        if best_path.exists():
            self.load_model_state(best_path)
        final_metrics: dict[str, float] = {}
        for split, loader in loaders.items():
            metrics = self.evaluate(loader, split=split, epoch=None)
            final_metrics.update({f"{split}_{k}": v for k, v in metrics.items()})
        return final_metrics

    def train_one_epoch(self, loader: DataLoader, *, epoch: int) -> dict[str, float]:
        self.model.train()
        totals: dict[str, float] = {"loss": 0.0, "loss_reg": 0.0, "loss_rank": 0.0, "loss_supcon": 0.0}
        steps = 0
        self.optimizer.zero_grad(set_to_none=True)
        iterator = tqdm(
            loader,
            total=len(loader),
            desc=f"Epoch {epoch:03d} [train]",
            disable=not self.use_tqdm,
            leave=True,
        )
        for idx, batch in enumerate(iterator, start=1):
            batch = self.move_batch(batch)
            group_keys = batch.get(self.train_cfg.rank_group_key)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(
                    mol_feats=batch["mol_feats"],
                    prot_feats=batch["prot_feats"],
                    residue_mask=batch["residue_mask"],
                    pocket_mask=batch["pocket_mask"],
                )
                loss, logs = compute_total_loss(outputs, batch["y"], self.loss_cfg, self.stage, group_keys)
                loss = loss / max(1, self.train_cfg.grad_accum_steps)
            self.scaler.scale(loss).backward()
            if idx % self.train_cfg.grad_accum_steps == 0 or idx == len(loader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            for key in totals:
                totals[key] += logs[key]
            steps += 1
            if idx == 1 or idx % max(1, self.train_cfg.progress_update_steps) == 0 or idx == len(loader):
                avg_loss = totals["loss"] / max(steps, 1)
                avg_reg = totals["loss_reg"] / max(steps, 1)
                if self.use_tqdm:
                    iterator.set_postfix(
                        cur=f"{logs['loss']:.4f}",
                        avg=f"{avg_loss:.4f}",
                        reg=f"{logs['loss_reg']:.4f}",
                    )
                elif self.train_cfg.show_progress:
                    print(
                        f"Epoch {epoch:03d} [train] step {idx}/{len(loader)} | "
                        f"cur_loss={logs['loss']:.4f} avg_loss={avg_loss:.4f} "
                        f"cur_reg={logs['loss_reg']:.4f} avg_reg={avg_reg:.4f}"
                    )
        return {key: value / max(steps, 1) for key, value in totals.items()}

    def evaluate(self, loader: DataLoader, split: str, epoch: int | None) -> dict[str, float]:
        self.model.eval()
        y_true: list[np.ndarray] = []
        y_pred: list[np.ndarray] = []
        logvar: list[np.ndarray] = []
        rows: list[dict[str, Any]] = []
        desc = f"Epoch {epoch:03d} [{split}]" if epoch is not None else f"Final [{split}]"
        iterator = tqdm(
            loader,
            total=len(loader),
            desc=desc,
            disable=not self.use_tqdm,
            leave=False,
        )
        with torch.no_grad():
            for batch in iterator:
                raw_ids = {
                    "compound_id": batch["compound_id"],
                    "target_id": batch["target_id"],
                    "assay_id": batch["assay_id"],
                }
                batch = self.move_batch(batch)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = self.model(
                        mol_feats=batch["mol_feats"],
                        prot_feats=batch["prot_feats"],
                        residue_mask=batch["residue_mask"],
                        pocket_mask=batch["pocket_mask"],
                    )
                pred = outputs["mu"].detach().float().cpu().numpy()
                var = outputs["logvar"].detach().float().cpu().numpy()
                true = batch["y"].detach().float().cpu().numpy()
                y_true.append(true)
                y_pred.append(pred)
                logvar.append(var)
                for i in range(len(pred)):
                    rows.append(
                        {
                            "compound_id": raw_ids["compound_id"][i],
                            "target_id": raw_ids["target_id"][i],
                            "assay_id": raw_ids["assay_id"][i],
                            "y": float(true[i]),
                            "pred_pic50": float(pred[i]),
                            "pred_logvar": float(var[i]),
                        }
                    )
        y_true_arr = np.concatenate(y_true) if y_true else np.asarray([])
        y_pred_arr = np.concatenate(y_pred) if y_pred else np.asarray([])
        metrics = regression_metrics(y_true_arr, y_pred_arr)
        if self.train_cfg.save_predictions and rows:
            pd.DataFrame(rows).to_csv(self.output_dir / f"{split}_predictions.csv", index=False)
        return metrics

    def move_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(self.device, non_blocking=True)
            else:
                moved[key] = value
        return moved

    def save_checkpoint(self, epoch: int, metrics: dict[str, float]) -> None:
        payload = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }
        torch.save(payload, self.output_dir / "best.ckpt")

    def load_model_state(self, path: str | Path) -> None:
        ckpt = torch.load(path, weights_only=True, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
