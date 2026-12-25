"""Pooled-feature architecture and objective from the study training scripts."""
import json
from pathlib import Path

import torch
from torch import nn


class CrossAttentionModel(nn.Module):
    def __init__(self, pro_dim, lig_dim, hidden_dim, nhead, dropout_rate, output_dim, activation):
        super().__init__()
        self.pro_projection = nn.Linear(pro_dim, hidden_dim)
        self.lig_projection = nn.Linear(lig_dim, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, nhead, dropout=dropout_rate, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), getattr(nn, activation)(),
                                nn.Dropout(dropout_rate), nn.Linear(hidden_dim, output_dim))

    def forward(self, protein, ligand):
        p = self.pro_projection(protein).unsqueeze(1)
        l = self.lig_projection(ligand).unsqueeze(1)
        pl, _ = self.cross_attn(p, l, l)
        lp, _ = self.cross_attn(l, p, p)
        pair = torch.cat((pl.squeeze(1), lp.squeeze(1)), dim=-1)
        return self.fc(self.dropout(pair)).squeeze(-1)


def build():
    params = json.loads(Path(__file__).with_name("params.json").read_text(encoding="utf-8"))
    return CrossAttentionModel(**params)


def objective(pred, labels):
    # Preserve the two label normalizations in the original ListLoss.
    target = labels.softmax(0).softmax(0)
    list_loss = -(target * torch.log(pred.softmax(0) + 1e-10)).sum()
    return nn.functional.mse_loss(pred, labels) + list_loss
