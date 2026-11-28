import torch
import torch.nn as nn
from transformers import AutoModel

from .data import ENCODERS


class GACN(nn.Module):
    """The target token of the context attends over each candidate gloss. A CNN and a BiLSTM read
    the token-level interaction between target and gloss, and an MLP turns everything into one
    score per candidate.

    heads: 'full' (CNN and BiLSTM), 'cnn', 'lstm' or 'attn' (cross-attention only), for the ablation.
    """

    def __init__(self, encoder, heads="full"):
        super().__init__()
        self.enc = AutoModel.from_pretrained(ENCODERS[encoder])
        d = self.enc.config.hidden_size
        self.heads = heads
        self.xatt = nn.MultiheadAttention(d, 8, dropout=0.1, batch_first=True)
        self.proj = nn.Linear(d, 256)
        self.convs = nn.ModuleList([nn.Conv1d(256, 128, k, padding=k // 2) for k in (2, 3, 4)])
        self.lstm = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        dim = d + (384 if heads in ("full", "cnn") else 0) + (256 if heads in ("full", "lstm") else 0)
        self.mlp = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, b):
        H = self.enc(input_ids=b["c_ids"], attention_mask=b["c_mask"]).last_hidden_state
        ht = H[torch.arange(H.size(0), device=H.device), b["t_idx"]]                     # (B, d)
        G = self.enc(input_ids=b["g_ids"], attention_mask=b["g_mask"]).last_hidden_state  # (N, Lg, d)
        q = ht[b["g_owner"]]                                                              # (N, d), one row per gloss
        pad = b["g_mask"] == 0
        att, _ = self.xatt(q[:, None, :], G, G, key_padding_mask=pad)
        feats = [att[:, 0] * q]
        if self.heads != "attn":
            X = self.proj(G * q[:, None, :]).masked_fill(pad[..., None], 0.0)             # (N, Lg, 256)
            if self.heads in ("full", "cnn"):
                xs = X.transpose(1, 2)
                for conv in self.convs:
                    c = torch.relu(conv(xs))[:, :, :X.size(1)].masked_fill(pad[:, None, :], -1e4)
                    feats.append(c.max(-1).values)
            if self.heads in ("full", "lstm"):
                o, _ = self.lstm(X)
                m = (~pad).float()[..., None]
                feats.append((o * m).sum(1) / m.sum(1).clamp(min=1))
        return self.mlp(torch.cat(feats, -1)).squeeze(-1)                                 # (N,)


class BiEncoder(nn.Module):
    """Same encoder and inputs as GACN, but the score is the dot product of the target token and
    the gloss [CLS] vectors (the bi-encoder of Blevins and Zettlemoyer, 2020, with one shared encoder)."""

    def __init__(self, encoder):
        super().__init__()
        self.enc = AutoModel.from_pretrained(ENCODERS[encoder])

    def forward(self, b):
        H = self.enc(input_ids=b["c_ids"], attention_mask=b["c_mask"]).last_hidden_state
        ht = H[torch.arange(H.size(0), device=H.device), b["t_idx"]]
        g = self.enc(input_ids=b["g_ids"], attention_mask=b["g_mask"]).last_hidden_state[:, 0]
        return (ht[b["g_owner"]] * g).sum(-1)


class Concat(nn.Module):
    """The ArabGlossBERT recipe: [CLS] context with the target in quotes [SEP] gloss [SEP] -> binary score."""

    def __init__(self, encoder):
        super().__init__()
        self.enc = AutoModel.from_pretrained(ENCODERS[encoder])
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.enc.config.hidden_size, 1))

    def forward(self, b):
        h = self.enc(input_ids=b["p_ids"], attention_mask=b["p_mask"], token_type_ids=b["p_tt"]).last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)


def build_model(system, encoder):
    """system: gacn, gacn-cnn, gacn-lstm, gacn-attn, biencoder or concat."""
    if system.startswith("gacn"):
        return GACN(encoder, system.split("-")[1] if "-" in system else "full")
    return BiEncoder(encoder) if system == "biencoder" else Concat(encoder)
