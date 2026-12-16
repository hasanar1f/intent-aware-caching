from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LPCHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        layers, dim = [], input_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            dim = hidden_dim
        layers.append(nn.Linear(dim, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class LPCModel:
    def __init__(self, path: str, device: Optional[str] = None):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(path, map_location="cpu")
        cfg = ckpt["config"]
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["bert_model_name"])
        self.embedder = AutoModel.from_pretrained(cfg["bert_model_name"], dtype=dtype).to(self.device).eval()
        self.head = LPCHead(cfg["input_dim"], cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"])
        self.head.load_state_dict(ckpt["model_state_dict"])
        self.head.to(self.device).eval()

    @torch.no_grad()
    def embed(self, texts: Sequence[str], batch_size: int = 32) -> torch.Tensor:
        out = torch.empty(len(texts), self.embedder.config.hidden_size)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            batch = self.tokenizer(
                [texts[i] for i in idx], padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            hidden = self.embedder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            out[idx] = F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).float().cpu()
        return out

    @torch.no_grad()
    def score(self, texts: Sequence[str], turns: Optional[Sequence[int]] = None) -> list[float]:
        turns = [0] * len(texts) if turns is None else list(turns)
        x = torch.cat([self.embed(texts), torch.tensor(turns, dtype=torch.float).unsqueeze(1)], 1).to(self.device)
        return torch.softmax(self.head(x), dim=1)[:, 1].tolist()
