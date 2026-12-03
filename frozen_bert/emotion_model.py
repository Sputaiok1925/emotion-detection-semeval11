"""Load a fine-tuned emotion model saved by finetune.py --save-model and use it for prediction.

Standalone (needs only torch, transformers, safetensors, numpy), so the app of participant 4 can use it.

    from emotion_model import FineTunedEmotionModel
    model = FineTunedEmotionModel.load("path/to/seed_42/model")
    model.predict_proba(["I am so happy!"])      # (1, 5) probabilities
    model.predict(["I am so happy!"])            # (1, 5) of 0/1, saved thresholds
    model.explain("I am so happy!")              # {"joy": {"probability": 0.93, "present": True}, ...}

Pass a LIST of texts to predict_proba / predict. Emotion order: see model.emotions
(anger, fear, joy, sadness, surprise).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer


class FineTunedEmotionModel:
    def __init__(self, bert, tokenizer, head_weight, head_bias, config: dict, device: torch.device):
        self.bert = bert.to(device).eval()               # eval mode: dropout off, deterministic
        self.tokenizer = tokenizer
        self.W = head_weight.to(device)                  # (5, hidden)
        self.b = head_bias.to(device)                    # (5,)
        self.config = config
        self.device = device
        self.emotions: List[str] = config["emotions"]
        self.pooling: str = config["pooling"]
        self.max_length: int = int(config["max_length"])
        self.thresholds = np.asarray(config["thresholds"], dtype=np.float32)
        for p in self.bert.parameters():
            p.requires_grad_(False)

    @classmethod
    def load(cls, path: Union[str, Path], device: str = "auto") -> "FineTunedEmotionModel":
        path = Path(path)
        config = json.loads((path / "emotion_config.json").read_text())
        dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                           else ("cpu" if device == "auto" else device))
        bert = AutoModel.from_pretrained(path)            # config.json + model.safetensors
        tokenizer = AutoTokenizer.from_pretrained(path)
        head = load_file(str(path / "head.safetensors"))
        return cls(bert, tokenizer, head["weight"], head["bias"], config, dev)

    @torch.inference_mode()
    def predict_proba(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("pass a list of texts, not a single string")
        texts = list(texts)
        out = np.zeros((len(texts), len(self.emotions)), dtype=np.float32)
        order = np.argsort([len(t) for t in texts])       # similar lengths together = less padding
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            hidden = self.bert(**enc).last_hidden_state
            if self.pooling == "cls":
                vec = hidden[:, 0]
            else:                                          # mean over real tokens, padding masked out
                m = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)
            logits = vec @ self.W.T + self.b               # the trained output layer
            out[idx] = torch.sigmoid(logits).float().cpu().numpy()
        return out

    def predict(self, texts: Sequence[str], thresholds: Optional[Union[float, Sequence[float]]] = None,
                batch_size: int = 32) -> np.ndarray:
        """0/1 matrix. Default thresholds: the ones saved with the model (tuned on dev)."""
        thr = self.thresholds if thresholds is None else np.asarray(thresholds, dtype=np.float32)
        return (self.predict_proba(texts, batch_size) >= thr).astype(int)

    def explain(self, text: str, thresholds: Optional[Union[float, Sequence[float]]] = None) -> Dict[str, dict]:
        thr = self.thresholds if thresholds is None else np.broadcast_to(
            np.asarray(thresholds, dtype=np.float32), (len(self.emotions),))
        p = self.predict_proba([text])[0]
        return {e: {"probability": float(p[i]), "present": bool(p[i] >= thr[i])}
                for i, e in enumerate(self.emotions)}
