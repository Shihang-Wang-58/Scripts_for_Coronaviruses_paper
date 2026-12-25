from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GEMDTAConfig:
    mol_dim: int = 2048
    prot_dim: int = 2560
    d_model: int = 512
    num_mol_tokens: int = 8
    num_cross_layers: int = 2
    num_heads: int = 8
    dropout: float = 0.1
    protein_mode: str = "fast"
    esm_model_name: str = "facebook/esm2_t36_3B_UR50D"
    use_lora: bool = False
    no_lora: bool = False
    lora_rank: int = 8
    lora_alpha: int = 16
    top_lora_layers: int = 6
    projection_dim: int = 128
    no_pocket_prior: bool = False
    no_cross_attention: bool = False
    global_only_protein: bool = False
    local_only_protein: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GEMDTAConfig":
        valid = {field.name for field in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if filtered.get("no_lora"):
            filtered["use_lora"] = False
        return cls(**filtered)


class MolecularBranch(nn.Module):
    """Project one GeminiMol vector into global and pseudo-token representations."""

    def __init__(self, mol_dim: int, d_model: int, num_tokens: int, dropout: float) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.proj = nn.Sequential(
            nn.Linear(mol_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.token_generator = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, num_tokens * d_model),
        )

    def forward(self, mol_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # mol_feats: [B, mol_dim]
        g_m = self.proj(mol_feats)  # [B, d_model]
        tokens = self.token_generator(g_m).view(mol_feats.size(0), self.num_tokens, -1)
        return tokens, g_m  # [B, K, d_model], [B, d_model]


class FastProteinBranch(nn.Module):
    """Project precomputed residue embeddings into the shared model dimension."""

    def __init__(self, prot_dim: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(prot_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, prot_feats: torch.Tensor) -> torch.Tensor:
        # prot_feats: [B, L, prot_dim]
        return self.proj(prot_feats)  # [B, L, d_model]


class ESMProteinBranch(nn.Module):
    """Optional HuggingFace ESM2 branch with optional PEFT LoRA.

    This branch is intentionally lazy-imported so fast mode does not require
    transformers or peft. The training scripts primarily target fast mode with
    precomputed embeddings for reproducible HPC runs.
    """

    def __init__(self, cfg: GEMDTAConfig) -> None:
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "Full ESM mode requires transformers. Install optional deps from requirements.txt."
            ) from exc

        self.esm = AutoModel.from_pretrained(cfg.esm_model_name)
        if cfg.use_lora:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError as exc:
                raise ImportError("LoRA mode requires peft.") from exc
            peft_cfg = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                target_modules=["query", "key", "value", "dense"],
                bias="none",
            )
            self.esm = get_peft_model(self.esm, peft_cfg)
        self.proj = nn.Sequential(
            nn.Linear(cfg.prot_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        return self.proj(hidden), attention_mask.bool()


class PocketAttention(nn.Module):
    """Pocket-aware attention pooling over residue tokens."""

    def __init__(self, d_model: int, use_pocket_prior: bool = True) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.use_pocket_prior = use_pocket_prior

    def forward(
        self,
        prot_tokens: torch.Tensor,
        residue_mask: torch.Tensor,
        pocket_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # prot_tokens: [B, L, d_model], residue_mask/pocket_mask: [B, L]
        logits = self.score(prot_tokens).squeeze(-1)
        if self.use_pocket_prior and pocket_mask is not None:
            logits = logits + self.beta * pocket_mask.float()
        logits = logits.masked_fill(~residue_mask.bool(), torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        pooled = torch.sum(prot_tokens * weights.unsqueeze(-1), dim=1)
        return pooled, weights  # [B, d_model], [B, L]


class CrossAttentionBlock(nn.Module):
    """Bidirectional molecule-protein cross-attention block."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_m_q = nn.LayerNorm(d_model)
        self.norm_p_kv = nn.LayerNorm(d_model)
        self.m_to_p = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_p_q = nn.LayerNorm(d_model)
        self.norm_m_kv = nn.LayerNorm(d_model)
        self.p_to_m = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_m_ff = nn.LayerNorm(d_model)
        self.norm_p_ff = nn.LayerNorm(d_model)
        self.ff_m = FeedForward(d_model, dropout)
        self.ff_p = FeedForward(d_model, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        mol_tokens: torch.Tensor,
        prot_tokens: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # mol_tokens: [B, K, d_model], prot_tokens: [B, L, d_model]
        m_q = self.norm_m_q(mol_tokens)
        p_kv = self.norm_p_kv(prot_tokens)
        m_update, _ = self.m_to_p(
            query=m_q,
            key=p_kv,
            value=p_kv,
            key_padding_mask=~residue_mask.bool(),
            need_weights=False,
        )
        mol_tokens = mol_tokens + self.dropout(m_update)

        p_q = self.norm_p_q(prot_tokens)
        m_kv = self.norm_m_kv(mol_tokens)
        p_update, _ = self.p_to_m(query=p_q, key=m_kv, value=m_kv, need_weights=False)
        prot_tokens = prot_tokens + self.dropout(p_update)

        mol_tokens = mol_tokens + self.dropout(self.ff_m(self.norm_m_ff(mol_tokens)))
        prot_tokens = prot_tokens + self.dropout(self.ff_p(self.norm_p_ff(prot_tokens)))
        return mol_tokens, prot_tokens


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedFusion(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        in_dim = d_model * 5
        self.gate = nn.Linear(in_dim, d_model)
        self.path_1 = nn.Linear(in_dim, d_model)
        self.path_2 = nn.Linear(in_dim, d_model)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate(x))
        h1 = F.gelu(self.path_1(x))
        h2 = F.gelu(self.path_2(x))
        return self.out(gate * h1 + (1.0 - gate) * h2)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (x * mask_f).sum(dim=1) / denom


class GEMDTA(nn.Module):
    """Pocket-aware, uncertainty-aware GEM-DTA model."""

    def __init__(self, cfg: GEMDTAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.molecular = MolecularBranch(cfg.mol_dim, cfg.d_model, cfg.num_mol_tokens, cfg.dropout)
        if cfg.protein_mode == "fast":
            self.protein = FastProteinBranch(cfg.prot_dim, cfg.d_model, cfg.dropout)
        elif cfg.protein_mode == "full":
            self.protein = ESMProteinBranch(cfg)
        else:
            raise ValueError(f"Unknown protein_mode: {cfg.protein_mode}")

        self.pocket_attention = PocketAttention(cfg.d_model, use_pocket_prior=not cfg.no_pocket_prior)
        self.cross_blocks = nn.ModuleList(
            [CrossAttentionBlock(cfg.d_model, cfg.num_heads, cfg.dropout) for _ in range(cfg.num_cross_layers)]
        )
        self.fusion = GatedFusion(cfg.d_model, cfg.dropout)
        self.affinity_head = nn.Linear(cfg.d_model, 1)
        self.uncertainty_head = nn.Linear(cfg.d_model, 1)
        self.projection_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.projection_dim),
        )

    def forward(
        self,
        mol_feats: torch.Tensor,
        prot_feats: torch.Tensor | None = None,
        residue_mask: torch.Tensor | None = None,
        pocket_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # mol_feats: [B, mol_dim]
        mol_tokens, g_m = self.molecular(mol_feats)

        if self.cfg.protein_mode == "fast":
            if prot_feats is None:
                raise ValueError("prot_feats is required in fast protein mode.")
            prot_tokens = self.protein(prot_feats)  # [B, L, d_model]
            if residue_mask is None:
                residue_mask = torch.ones(prot_tokens.shape[:2], dtype=torch.bool, device=prot_tokens.device)
        else:
            if input_ids is None or attention_mask is None:
                raise ValueError("input_ids and attention_mask are required in full protein mode.")
            prot_tokens, residue_mask = self.protein(input_ids, attention_mask)

        h_p_loc, pocket_weights = self.pocket_attention(prot_tokens, residue_mask, pocket_mask)
        h_p_glob = masked_mean(prot_tokens, residue_mask)

        if self.cfg.no_cross_attention:
            mol_cross = mol_tokens
            prot_cross = prot_tokens
        else:
            mol_cross = mol_tokens
            prot_cross = prot_tokens
            for block in self.cross_blocks:
                mol_cross, prot_cross = block(mol_cross, prot_cross, residue_mask)

        h_m_cross = mol_cross.mean(dim=1)
        h_p_cross = masked_mean(prot_cross, residue_mask)

        if self.cfg.global_only_protein:
            h_p_loc = torch.zeros_like(h_p_loc)
            h_p_cross = torch.zeros_like(h_p_cross)
        if self.cfg.local_only_protein:
            h_p_glob = torch.zeros_like(h_p_glob)
            h_p_cross = torch.zeros_like(h_p_cross)

        fused_input = torch.cat([g_m, h_m_cross, h_p_loc, h_p_glob, h_p_cross], dim=-1)
        h = self.fusion(fused_input)
        mu = self.affinity_head(h).squeeze(-1)
        logvar = self.uncertainty_head(h).squeeze(-1).clamp(min=-10.0, max=5.0)
        z = F.normalize(self.projection_head(h), dim=-1)
        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "pocket_weights": pocket_weights,
            "fused": h,
        }
