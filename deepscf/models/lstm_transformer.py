import torch
import torch.nn as nn

# --- helpers ---
def ensure_valid_kpm(kpm, L, device):
    if kpm is None:
        return None
    kpm = kpm.to(device=device, dtype=torch.bool)
    assert kpm.dim() == 2 and kpm.size(1) == L, f"kpm shape {tuple(kpm.shape)} vs L={L}"
    # guard fully-masked rows (length==0)
    fully_masked = kpm.all(dim=1)
    if fully_masked.any():
        kpm = kpm.clone()
        kpm[fully_masked, 0] = False
    return kpm

class BiLSTMBlock(nn.Module):
    """BiLSTM that preserves tokenwise shape [B,L,D] with packing (optional)."""
    def __init__(self, in_dim, out_dim, num_layers=1, dropout=0.0):
        super().__init__()
        assert out_dim % 2 == 0, "out_dim must be even for bidirectional LSTM"
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=out_dim // 2,      # per direction
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
    def forward(self, x, lengths=None, use_cudnn=True):
        # x: [B,L,E]
        x = x.float().contiguous()
        if lengths is None:
            # cuDNN guard
            try:
                ctx = torch.backends.cudnn.flags(enabled=use_cudnn)
                with ctx:
                    y, _ = self.lstm(x)
            except RuntimeError:
                with torch.backends.cudnn.flags(enabled=False):
                    y, _ = self.lstm(x)
            return y
        # pack variable lengths
        lengths_t = torch.as_tensor(lengths, device=x.device)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths_t, batch_first=True, enforce_sorted=False)
        try:
            ctx = torch.backends.cudnn.flags(enabled=use_cudnn)
            with ctx:
                packed_out, _ = self.lstm(packed)
        except RuntimeError:
            with torch.backends.cudnn.flags(enabled=False):
                packed_out, _ = self.lstm(packed)
        y, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # [B,L,D]
        return y

class SCFTokenLSTMTransformer(nn.Module):
    """
    Serial hybrid: Linear -> BiLSTM -> TransformerEncoder -> tokenwise head.
    - inputs:  x [B, L, E]
    - outputs: [B, L]
    """
    def __init__(self,
                 embed_dim=1280,
                 model_dim=512,          # internal feature dim D
                 lstm_layers=1,
                 lstm_dropout=0.0,
                 tfm_layers=4,
                 nhead=8,
                 tfm_dropout=0.1,
                 norm_first=True,
                 use_cudnn=True,
                 heteroscedastic=False   # predict mean+logvar per token (optional)
                 ):
        super().__init__()
        assert model_dim % nhead == 0, "model_dim must be divisible by nhead"
        self.use_cudnn = use_cudnn
        self.hetero = heteroscedastic

        # Project embeddings to model_dim
        self.proj = nn.Linear(embed_dim, model_dim)

        # Local order modeling
        self.bilstm = BiLSTMBlock(model_dim, model_dim, num_layers=lstm_layers, dropout=lstm_dropout)

        # Global context modeling
        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=nhead,
            dim_feedforward=model_dim * 4,
            dropout=tfm_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=tfm_layers)

        # Tokenwise regression head
        out_dim = 2 if heteroscedastic else 1
        self.head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Dropout(tfm_dropout),
            nn.Linear(model_dim, out_dim)
        )

    def forward(self, x, lengths=None, key_padding_mask=None):
        """
        x: [B,L,E]
        lengths: Optional[List[int]] (used for the BiLSTM packing)
        key_padding_mask: Optional[BoolTensor] [B,L], True = PAD
        returns: [B,L] (or [B,L,2] if heteroscedastic)
        """
        assert x.dim() == 3, f"Expected [B,L,E], got {tuple(x.shape)}"
        B, L, _ = x.shape
        x = x.float().contiguous()

        # Create/validate mask (and guard fully-masked rows)
        kpm = key_padding_mask
        if kpm is None and lengths is not None:
            kpm = torch.arange(L, device=x.device)[None, :] >= torch.as_tensor(lengths, device=x.device)[:, None]
        kpm = ensure_valid_kpm(kpm, L, x.device)  # None or bool [B,L]

        # 1) Input projection
        h = self.proj(x)
        if not torch.isfinite(h).all():
            raise RuntimeError("NaN/Inf after projection")

        # 2) Local order with BiLSTM (packing ignores pads; cuDNN guarded)
        h = self.bilstm(h, lengths=lengths, use_cudnn=self.use_cudnn)
        if not torch.isfinite(h).all():
            raise RuntimeError("NaN/Inf after BiLSTM")

        # 3) Global context with Transformer (uses src_key_padding_mask)
        h = self.encoder(h, src_key_padding_mask=kpm)
        if not torch.isfinite(h).all():
            raise RuntimeError("NaN/Inf after Transformer")

        # 4) Tokenwise head
        out = self.head(h)
        if self.hetero:
            # return [B,L,2] -> (mu, logvar)
            return out
        return out.squeeze(-1)  # [B,L]