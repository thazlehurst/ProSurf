# scf_awdlstm.py
# Tokenwise AWD-LSTM for sequence regression (PyTorch)
# Usage:
#   from scf_awdlstm import TokenAWDLSTM, mask_from_lengths, heteroscedastic_nll, build_scf_awdlstm
#   model = build_scf_awdlstm(embed_dim=1280, hidden_dim=512, num_layers=2, bidirectional=True)

from typing import List, Optional
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

__all__ = [
    "TokenAWDLSTM",
    "mask_from_lengths",
    "heteroscedastic_nll",
    "build_scf_awdlstm",
]

# -----------------------------
# Helpers
# -----------------------------


class LockedDropout(nn.Module):
    """Variational (time-locked) dropout: same mask across timesteps."""

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        # x: [B, L, D] -> mask: [B, 1, D]
        m = x.new_empty(x.size(0), 1, x.size(2)).bernoulli_(1 - self.p).div_(1 - self.p)
        return x * m


class WeightDrop(nn.Module):
    """
    DropConnect on specified recurrent weight names of an RNN module (e.g. 'weight_hh_l0', 'weight_hh_l0_reverse').
    Adapted from AWD-LSTM implementations.
    """

    def __init__(self, module: nn.Module, weights: List[str], p: float = 0.5) -> None:
        super().__init__()
        self.module = module
        self.weights = list(weights)
        self.p = float(p)

        # Move the raw weights to parameters in this wrapper, and remove them from the wrapped module
        for w in self.weights:
            raw = getattr(self.module, w)
            self.register_parameter(w + "_raw", nn.Parameter(raw.data))
            delattr(self.module, w)

    def _setweights(self) -> None:
        for w in self.weights:
            raw = getattr(self, w + "_raw")
            if self.training and self.p > 0.0:
                dropped = nn.functional.dropout(raw, p=self.p, training=True)
            else:
                dropped = raw
            setattr(self.module, w, dropped)

    def forward(self, *args, **kwargs):
        self._setweights()
        return self.module(*args, **kwargs)


def weight_names(num_layers: int, bidirectional: bool) -> List[str]:
    names = []
    for i in range(num_layers):
        names.append(f"weight_hh_l{i}")
        if bidirectional:
            names.append(f"weight_hh_l{i}_reverse")
    return names


def init_lstm_(lstm: nn.LSTM) -> None:
    """Orthogonal recurrent, Xavier input, and +1 forget-gate bias."""
    for name, p in lstm.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(p)
        elif "weight_hh" in name:
            nn.init.orthogonal_(p)
        elif "bias" in name:
            p.data.zero_()
            # PyTorch gate order: [i, f, g, o]
            hidden = p.numel() // 4
            p.data[hidden : 2 * hidden] = 1.0  # forget gate +1


def mask_from_lengths(
    lengths: Optional[List[int]], L: int, device: torch.device
) -> Optional[torch.Tensor]:
    """
    Build key padding mask [B, L] with True for PAD, given per-sequence lengths.
    Ensures no fully-masked rows (first token forced valid) to avoid attention/LSTM NaNs.
    """
    if lengths is None:
        return None
    kpm = (
        torch.arange(L, device=device)[None, :]
        >= torch.as_tensor(lengths, device=device)[:, None]
    )
    fully = kpm.all(dim=1)
    if fully.any():
        kpm = kpm.clone()
        kpm[fully, 0] = False
    return kpm  # bool [B,L]


def heteroscedastic_nll(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Gaussian NLL with per-token variance. Shapes: [B,L] each (after squeeze).
    mask: bool [B,L], True keeps token (i.e., valid positions).
    """
    nll = 0.5 * (torch.exp(-logvar) * (target - mu) ** 2 + logvar)
    return nll[mask].mean() if mask is not None else nll.mean()


# -----------------------------
# Model
# -----------------------------


class TokenAWDLSTM(nn.Module):
    """
    Tokenwise AWD-LSTM:
      - LayerNorm on inputs/outputs
      - Locked dropout on inputs and between RNN layers
      - Optional WeightDrop (DropConnect) on recurrent matrices
      - Robust LSTM init (orthogonal hh, xavier ih, +1 forget bias)
    Inputs:  x [B, L, E], optional lengths List[int]
    Outputs: [B, L]  (or [B, L, 2] if heteroscedastic=True -> (mu, logvar))
    """

    def __init__(
        self,
        embed_dim: int = 1280,
        hidden_dim: int = 512,
        num_layers: int = 2,
        bidirectional: bool = True,
        drop_i: float = 0.1,
        drop_h: float = 0.3,
        drop_w: float = 0.0,  # DropConnect p for recurrent weights (0 to disable)
        head_drop: float = 0.3,
        heteroscedastic: bool = False,
        use_cudnn: bool = True,  # set False on Windows if cuDNN RNNs act up
    ) -> None:
        super().__init__()
        assert (
            hidden_dim % (2 if bidirectional else 1) == 0
        ), "hidden_dim must divide num_directions"
        self.hetero = heteroscedastic
        self.use_cudnn = use_cudnn

        self.in_norm = nn.LayerNorm(embed_dim)
        self.lock_i = LockedDropout(drop_i)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim // (2 if bidirectional else 1),
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.0,  # we apply our own locked dropout between layers
        )
        init_lstm_(self.lstm)

        # Optional recurrent DropConnect
        if drop_w > 0.0:
            self.rnn = WeightDrop(
                self.lstm, weight_names(num_layers, bidirectional), p=drop_w
            )
        else:
            self.rnn = self.lstm

        self.lock_h = LockedDropout(drop_h)
        self.out_norm = nn.LayerNorm(hidden_dim)

        out_dim = 2 if heteroscedastic else 1
        self.head = nn.Sequential(nn.Dropout(head_drop), nn.Linear(hidden_dim, out_dim))

    def forward(
        self,
        x: torch.Tensor,  # [B, L, E]
        lengths: Optional[List[int]] = None,
        h0: Optional[torch.Tensor] = None,  # (layers*dirs, B, hidden)
        c0: Optional[torch.Tensor] = None,  # (layers*dirs, B, hidden)
    ) -> torch.Tensor:
        assert x.dim() == 3, f"Expected [B,L,E], got {tuple(x.shape)}"
        x = self.in_norm(x.float())
        x = self.lock_i(x)

        # cuDNN guard context (helps on Windows if needed)
        cudnn_ctx = torch.backends.cudnn.flags(enabled=self.use_cudnn)

        if lengths is not None:
            lens = torch.as_tensor(lengths, device=x.device)
            packed = pack_padded_sequence(
                x, lens, batch_first=True, enforce_sorted=False
            )
            try:
                with cudnn_ctx:
                    y_packed, _ = self.rnn(
                        packed,
                        (h0, c0) if (h0 is not None and c0 is not None) else None,
                    )
            except RuntimeError:
                # fallback without cuDNN if it misbehaves
                with torch.backends.cudnn.flags(enabled=False):
                    y_packed, _ = self.rnn(
                        packed,
                        (h0, c0) if (h0 is not None and c0 is not None) else None,
                    )
            y, _ = pad_packed_sequence(y_packed, batch_first=True)  # [B, L, H]
        else:
            try:
                with cudnn_ctx:
                    y, _ = self.rnn(
                        x, (h0, c0) if (h0 is not None and c0 is not None) else None
                    )
            except RuntimeError:
                with torch.backends.cudnn.flags(enabled=False):
                    y, _ = self.rnn(
                        x, (h0, c0) if (h0 is not None and c0 is not None) else None
                    )

        y = self.lock_h(y)
        y = self.out_norm(y)

        out = self.head(y)
        return out if self.hetero else out.squeeze(-1)  # [B,L] if hetero==False


# -----------------------------
# Convenience factory
# -----------------------------


def build_scf_awdlstm(
    embed_dim: int = 1280,
    hidden_dim: int = 512,
    num_layers: int = 2,
    bidirectional: bool = True,
    heteroscedastic: bool = False,
    drop_i: float = 0.1,
    drop_h: float = 0.3,
    drop_w: float = 0.0,
    head_drop: float = 0.3,
    use_cudnn: bool = True,
) -> TokenAWDLSTM:
    """
    Create a tuned AWD-LSTM tokenwise regressor with sensible defaults.
    """
    return TokenAWDLSTM(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        bidirectional=bidirectional,
        drop_i=drop_i,
        drop_h=drop_h,
        drop_w=drop_w,
        head_drop=head_drop,
        heteroscedastic=heteroscedastic,
        use_cudnn=use_cudnn,
    )
