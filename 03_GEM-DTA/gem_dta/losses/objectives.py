from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass
class LossConfig:
    lambda_rank: float = 0.2
    lambda_con: float = 0.05
    supcon_bins: int = 5
    supcon_temperature: float = 0.1
    rank_min_delta: float = 0.0
    rank_same_group_only: bool = True
    no_ranking_loss: bool = False
    no_contrastive_loss: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "LossConfig":
        valid = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


def heteroscedastic_regression_loss(mu: torch.Tensor, logvar: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y = y.view_as(mu)
    inv_var = torch.exp(-logvar)
    return torch.mean(0.5 * (y - mu).pow(2) * inv_var + 0.5 * logvar)


def pairwise_ranking_loss(
    mu: torch.Tensor,
    y: torch.Tensor,
    group_keys: Sequence[str] | None = None,
    min_delta: float = 0.0,
    same_group_only: bool = True,
) -> torch.Tensor:
    batch_size = y.numel()
    if batch_size < 2:
        return mu.new_zeros(())
    i, j = torch.triu_indices(batch_size, batch_size, offset=1, device=mu.device)
    y_diff = y[i] - y[j]
    keep = y_diff.abs() > min_delta
    if group_keys is not None and same_group_only:
        same_group = torch.tensor(
            [group_keys[int(a)] == group_keys[int(b)] for a, b in zip(i.cpu(), j.cpu())],
            dtype=torch.bool,
            device=mu.device,
        )
        keep = keep & same_group
    if not torch.any(keep):
        return mu.new_zeros(())
    sign = torch.sign(y_diff[keep])
    score_diff = mu[i[keep]] - mu[j[keep]]
    return F.softplus(-sign * score_diff).mean()


def _make_bins(y: torch.Tensor, num_bins: int) -> torch.Tensor:
    if num_bins <= 1 or torch.isclose(y.max(), y.min()):
        return torch.zeros_like(y, dtype=torch.long)
    scaled = (y - y.min()) / (y.max() - y.min()).clamp_min(1e-8)
    return torch.clamp((scaled * num_bins).long(), max=num_bins - 1)


def supervised_contrastive_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    num_bins: int = 5,
    temperature: float = 0.1,
) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_zeros(())
    labels = _make_bins(y.detach(), num_bins)
    same = labels.unsqueeze(0).eq(labels.unsqueeze(1))
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    positives = same & ~eye
    valid_anchor = positives.any(dim=1)
    if not torch.any(valid_anchor):
        return z.new_zeros(())

    logits = torch.matmul(z, z.t()) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    logits = logits.masked_fill(eye, torch.finfo(logits.dtype).min)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    mean_log_prob_pos = (positives.float() * log_prob).sum(dim=1) / positives.float().sum(dim=1).clamp_min(1.0)
    return -mean_log_prob_pos[valid_anchor].mean()


def compute_total_loss(
    outputs: dict[str, torch.Tensor],
    y: torch.Tensor,
    cfg: LossConfig,
    stage: str,
    group_keys: Sequence[str] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    y = y.view(-1)
    reg = heteroscedastic_regression_loss(outputs["mu"], outputs["logvar"], y)
    rank = outputs["mu"].new_zeros(())
    con = outputs["mu"].new_zeros(())

    if stage == "finetune" and not cfg.no_ranking_loss:
        rank = pairwise_ranking_loss(
            outputs["mu"],
            y,
            group_keys=group_keys,
            min_delta=cfg.rank_min_delta,
            same_group_only=cfg.rank_same_group_only,
        )
    if not cfg.no_contrastive_loss:
        con = supervised_contrastive_loss(outputs["z"], y, cfg.supcon_bins, cfg.supcon_temperature)

    total = reg + cfg.lambda_con * con
    if stage == "finetune":
        total = total + cfg.lambda_rank * rank
    logs = {
        "loss": float(total.detach().cpu()),
        "loss_reg": float(reg.detach().cpu()),
        "loss_rank": float(rank.detach().cpu()),
        "loss_supcon": float(con.detach().cpu()),
    }
    return total, logs
