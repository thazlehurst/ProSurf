import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True  # once at startup
torch.set_float32_matmul_precision("high")  # PyTorch ≥2.0


class SCFPredictor(nn.Module):
    def __init__(self, embed_dim=1280, hidden_dim=512):
        super().__init__()
        # self.esm_model = esm_model
        self.regressor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, embeddings):
        # with torch.no_grad():
        # results = self.esm_model(tokens, repr_layers=[33])
        scf_pred = self.regressor(embeddings).squeeze(-1)  # [batch, seq_len]
        return scf_pred


# works ok
class SCFPredictorLSTMTokenwise(nn.Module):
    def __init__(
        self,
        embed_dim=1280,
        hidden_dim=512,
        num_layers=1,
        bidirectional=True,
        dropout=0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim // (2 if bidirectional else 1),
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Keep references to head submodules so we can call LayerNorm directly
        self.ln = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def _lstm_forward(self, embeddings, lengths=None):
        if embeddings.dim() == 2:
            embeddings = embeddings.unsqueeze(1)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embeddings, lengths=lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True
            )  # [B,L,H]
        else:
            lstm_out, _ = self.lstm(embeddings)
        return lstm_out  # [B,L,H]

    def forward(self, embeddings, lengths=None):
        lstm_out = self._lstm_forward(embeddings, lengths)
        z = self.ln(lstm_out)
        z = self.relu(z)
        z = self.drop(z)
        logits = self.out(z).squeeze(-1)  # [B,L]
        return logits

    @torch.no_grad()
    def forward_with_features(self, embeddings, lengths=None, pool: str | None = None):
        """
        Returns:
          token_feats: [B,L,H]  (post-LayerNorm, pre-Linear, after ReLU+Dropout if you keep them)
          logits:      [B,L]
          seq_feats:   [B,H] if pool in {'mean','last','attn'}, else None
        """
        lstm_out = self._lstm_forward(embeddings, lengths)  # [B,L,H]
        token_feats = self.ln(lstm_out)  # <-- best tap point for clustering
        # If you want exactly what the linear sees, keep ReLU/Dropout:
        token_feats_lin_input = self.drop(self.relu(token_feats))

        logits = self.out(token_feats_lin_input).squeeze(-1)  # [B,L]

        seq_feats = None
        if pool is not None:
            if pool == "mean":
                if lengths is None:
                    seq_feats = token_feats.mean(dim=1)
                else:
                    L = token_feats.size(1)
                    mask = (
                        torch.arange(L, device=token_feats.device)[None, :]
                        < torch.as_tensor(lengths, device=token_feats.device)[:, None]
                    )
                    seq_feats = (token_feats * mask.unsqueeze(-1)).sum(
                        dim=1
                    ) / mask.sum(dim=1, keepdim=True).clamp(min=1)
            elif pool == "last":
                if lengths is None:
                    seq_feats = token_feats[:, -1, :]
                else:
                    idx = (
                        torch.as_tensor(lengths, device=token_feats.device) - 1
                    ).clamp(min=0)
                    seq_feats = token_feats[
                        torch.arange(token_feats.size(0), device=token_feats.device),
                        idx,
                    ]
            else:
                raise ValueError("pool must be None | 'mean' | 'last'")
        return token_feats, logits, seq_feats


# works ok
class SCFTokenBiGRU(nn.Module):
    def __init__(
        self,
        embed_dim=1280,
        hidden_dim=512,
        num_layers=1,
        bidirectional=True,
        dropout=0.3,
    ):
        super().__init__()
        assert hidden_dim % (2 if bidirectional else 1) == 0
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim // (2 if bidirectional else 1),
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, lengths=None):
        y, _ = self.gru(x)  # [B,L,H]
        return self.head(y).squeeze(-1)


###


class SCFTokenTransformer(nn.Module):
    def __init__(
        self,
        embed_dim=1280,
        model_dim=512,
        num_layers=4,
        nhead=8,
        drop=0.1,
        norm_first=True,
    ):
        super().__init__()
        assert model_dim % nhead == 0
        self.inp = nn.Linear(embed_dim, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=nhead,
            dim_feedforward=model_dim * 4,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Dropout(drop), nn.Linear(model_dim, 1)
        )

    def forward(self, x, key_padding_mask=None):
        assert x.dim() == 3
        x = x.float().contiguous()

        if key_padding_mask is not None:
            # must be bool on SAME device as x
            key_padding_mask = key_padding_mask.to(device=x.device, dtype=torch.bool)
            # guard fully-masked rows (length==0)
            fully_masked = key_padding_mask.all(dim=1)
            if fully_masked.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[fully_masked, 0] = False

        h = self.inp(x)
        if not torch.isfinite(h).all():
            raise RuntimeError("NaN/Inf before encoder")

        h = self.enc(h, src_key_padding_mask=key_padding_mask)
        if not torch.isfinite(h).all():
            raise RuntimeError("NaN/Inf after encoder")

        out = self.head(h).squeeze(-1)
        return out


####


class BNChannels(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x):  # x: [B, L, C]
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class DepthwiseConv1d(nn.Module):
    def __init__(self, c, k=9):
        super().__init__()
        self.conv = nn.Conv1d(c, c, k, groups=c, padding=k // 2)

    def forward(self, x):  # [B, L, C]
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d, nhead=8, drop=0.1, k=9):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.conv = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GLU(dim=-1),
            DepthwiseConv1d(d, k=k),
            BNChannels(d),  # correct channel BN
            nn.ReLU(),
            nn.Linear(d, d),
            nn.Dropout(drop),
        )
        self.norm3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d)
        )

    def forward(self, x, key_padding_mask=None):
        # MHSA with guard against all-pad rows
        kpm = key_padding_mask
        if kpm is not None:
            kpm = kpm.to(dtype=torch.bool, device=x.device)
            fully_masked = kpm.all(dim=1)
            if fully_masked.any():
                kpm = kpm.clone()
                kpm[fully_masked, 0] = False

        x = (
            x
            + self.attn(
                self.norm1(x),
                self.norm1(x),
                self.norm1(x),
                key_padding_mask=kpm,
                need_weights=False,
            )[0]
        )
        xc = self.norm2(x)
        x = x + self.conv(xc)
        return x + self.ffn(self.norm3(x))


class SCFTokenConformerLite(nn.Module):
    def __init__(self, embed_dim=1280, d=512, layers=4, nhead=8, drop=0.1, k=9):
        super().__init__()
        assert d % nhead == 0
        self.proj = nn.Linear(embed_dim, d)
        self.blocks = nn.ModuleList(
            [ConformerBlock(d, nhead=nhead, drop=drop, k=k) for _ in range(layers)]
        )
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 1))

    def forward(self, x, key_padding_mask=None):
        h = self.proj(x).float().contiguous()
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(torch.bool)
        for blk in self.blocks:
            h = blk(h, key_padding_mask=key_padding_mask)
        return self.out(h).squeeze(-1)


####


class gMLPBlock(nn.Module):
    def __init__(self, d, drop=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)  # gated MLP
        y = self.fc2(u * torch.sigmoid(v))
        return x + self.drop(y)


class SCFTokengMLP(nn.Module):
    def __init__(self, embed_dim=1280, d=512, layers=6, drop=0.1):
        super().__init__()
        self.proj = nn.Linear(embed_dim, d)
        self.blocks = nn.Sequential(*[gMLPBlock(d, drop) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 1))

    def forward(self, x):  # [B,L,E]
        h = self.proj(x)
        h = self.blocks(h)
        return self.head(h).squeeze(-1)


# smoothed


class GlobalSCFTrendMultiScaleRegressor(nn.Module):
    def __init__(
        self,
        embedding_dim=1280,
        lstm_hidden=384,
        lstm_layers=3,
        max_len=4096,
        pool_sizes=(5, 15, 51),
    ):
        super().__init__()

        self.pool_sizes = pool_sizes
        self.input_dim = embedding_dim * (1 + len(pool_sizes))

        self.bilstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        self.pos_embed = nn.Embedding(max_len, 1)

        self.output_layer = nn.Linear(2 * lstm_hidden, 1)

    def forward(self, x):
        """
        x: [B, L, D] - ESM embeddings
        Returns:
            out: [B, L] - smoothed SCF prediction
        """
        B, L, D = x.shape
        multi = [x]

        # Multi-scale average pooling on input
        for k in self.pool_sizes:
            pooled = F.avg_pool1d(
                x.transpose(1, 2), kernel_size=k, stride=1, padding=k // 2
            ).transpose(1, 2)
            multi.append(pooled)

        x = torch.cat(multi, dim=-1)  # [B, L, D * (1 + len(pool_sizes))]

        x, _ = self.bilstm(x)  # [B, L, 2H]
        out = self.output_layer(x).squeeze(-1)  # [B, L]

        # Learnable trend bias
        positions = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        trend_bias = self.pos_embed(positions).squeeze(-1)
        out = out + trend_bias

        return out


class GlobalSCFTrendRegressor(nn.Module):
    def __init__(
        self, embedding_dim=1280, lstm_hidden=384, lstm_layers=3, max_len=4096
    ):
        super().__init__()

        # BiLSTM to capture long-range global structure
        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        # Optional positional bias (learned)
        self.pos_embed = nn.Embedding(max_len, 1)

        # Final linear layer to output per-residue SCF
        self.output_layer = nn.Linear(2 * lstm_hidden, 1)

    def forward(self, x):
        """
        x: [B, L, D] - ESM embeddings
        Returns:
            out: [B, L] - global SCF prediction
        """
        B, L, _ = x.shape

        x, _ = self.bilstm(x)  # [B, L, 2H]
        out = self.output_layer(x).squeeze(-1)  # [B, L]

        # Add learnable positional trend bias
        positions = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        trend_bias = self.pos_embed(positions).squeeze(-1)  # [B, L]
        out = out + trend_bias

        return out


class ESM_DualScaleSCFRegressor(nn.Module):
    def __init__(self, embedding_dim=1280, lstm_hidden=256, lstm_layers=2, dropout=0.1):
        super().__init__()

        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Trend head: predicts smooth, large-scale signal
        self.trend_head = nn.Sequential(
            nn.Linear(2 * lstm_hidden, 2 * lstm_hidden),
            nn.ReLU(),
            nn.Linear(2 * lstm_hidden, 1),
        )

        # Residual head: predicts fine detail
        self.residual_head = nn.Sequential(
            nn.Conv1d(2 * lstm_hidden, lstm_hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(lstm_hidden, 1, kernel_size=3, padding=1),
        )

    def forward(self, x, mask=None):
        """
        x: [B, L, D] - ESM embeddings
        Returns: [B, L] final SCF prediction = trend + residual
        """
        B, L, _ = x.shape

        x, _ = self.bilstm(x)  # [B, L, 2H]
        x = self.dropout(x)

        trend = self.trend_head(x).squeeze(-1)  # [B, L]

        x_conv = x.transpose(1, 2)  # [B, 2H, L]
        residual = self.residual_head(x_conv).squeeze(1)  # [B, L]

        output = trend + residual  # combine coarse and fine
        return output, trend, residual


class ESM_CNN_BiLSTM_GlobalEnhancedRegressor(nn.Module):
    def __init__(
        self,
        embedding_dim=1280,
        conv_channels=256,
        lstm_hidden=256,
        lstm_layers=2,
        dropout=0.2,
        max_len=4096,
    ):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(embedding_dim, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.bilstm = nn.LSTM(
            input_size=conv_channels + 1,  # +1 for normalized position
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Learnable global context projector
        self.global_proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # [B, C, 1]
            nn.Conv1d(2 * lstm_hidden, lstm_hidden, kernel_size=1),
            nn.ReLU(),
        )

        # Per-position learnable bias
        self.residue_bias = nn.Embedding(max_len, 1)

        # Output layer takes: [local (2H), global (2H), position (1)]
        self.output_layer = nn.Linear(3 * lstm_hidden + 1, 1)

    def forward(self, x, mask=None):
        """
        x: [B, L, D] - ESM per-residue embeddings
        mask: [B, L] - padding mask (True = pad)
        """
        B, L, D = x.shape

        # Normalized position input
        pos = torch.arange(L, device=x.device).float() / L
        pos = pos.unsqueeze(0).expand(B, L).unsqueeze(-1)  # [B, L, 1]

        # CNN path
        x = x.transpose(1, 2)  # [B, D, L]
        x = self.conv(x)  # [B, conv_channels, L]
        x = x.transpose(1, 2)  # [B, L, conv_channels]

        # Add position feature
        x = torch.cat([x, pos], dim=-1)  # [B, L, conv_channels + 1]

        # BiLSTM
        x, _ = self.bilstm(x)  # [B, L, 2H]
        x = self.dropout(x)

        # Global context broadcast
        global_avg = x.transpose(1, 2)  # [B, 2H, L]
        global_feat = self.global_proj(global_avg)  # [B, 2H, 1]
        global_feat = global_feat.transpose(1, 2).expand(-1, L, -1)  # [B, L, 2H]

        # Position-dependent bias
        positions = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)  # [B, L]
        _ = self.residue_bias(positions).squeeze(-1)  # [B, L]

        # Final feature: concat local + global + pos
        pos_feat = pos  # already [B, L, 1]
        full = torch.cat([x, global_feat, pos_feat], dim=-1)  # [B, L, 4H + 1]

        out = self.output_layer(full).squeeze(-1)  # [B, L]
        # out = out + pos_bias  # add learned position-wise bias

        if not self.training:
            with torch.no_grad():
                print(
                    f"[DEBUG] Output SCF std per sequence: {out.std(dim=1).mean().item():.4f}"
                )

        return out


class ESM_CNN_BiLSTM_GlobalRegressor(nn.Module):
    def __init__(
        self,
        embedding_dim=1280,
        conv_channels=256,
        lstm_hidden=256,
        lstm_layers=2,
        dropout=0.2,
    ):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(embedding_dim, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.bilstm = nn.LSTM(
            input_size=conv_channels + 1,  # +1 for normalized position input
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Output layer now takes: BiLSTM(2H) + global (2H) + position (1) → 4H + 1
        self.output_layer = nn.Sequential(nn.Linear(4 * lstm_hidden + 1, 1))

    def forward(self, x, mask=None):
        """
        x: [B, L, D] - ESM embeddings
        mask: [B, L] - True where padding
        Returns: [B, L] - per-residue SCF values
        """
        B, L, D = x.shape

        # Positional input as normalized coordinate
        pos = torch.arange(L, device=x.device).float() / L
        pos = pos.unsqueeze(0).expand(B, L).unsqueeze(-1)  # [B, L, 1]

        # CNN expects [B, D, L]
        x = x.transpose(1, 2)  # [B, D, L]
        x = self.conv(x)  # [B, conv_channels, L]
        x = x.transpose(1, 2)  # [B, L, conv_channels]

        # Add position as feature
        x = torch.cat([x, pos], dim=-1)  # [B, L, conv_channels + 1]

        # BiLSTM for global context
        x, _ = self.bilstm(x)  # [B, L, 2H]
        x = self.dropout(x)

        # Global mean feature
        global_feat = x.mean(dim=1, keepdim=True)  # [B, 1, 2H]
        global_feat = global_feat.expand(-1, L, -1)  # [B, L, 2H]

        # Concatenate global and positional feature
        x = torch.cat([x, global_feat, pos], dim=-1)  # [B, L, 4H + 1]

        out = self.output_layer(x).squeeze(-1)  # [B, L]

        if not self.training:
            with torch.no_grad():
                print(
                    f"[DEBUG] Output SCF std per sequence: {out.std(dim=1).mean().item():.4f}"
                )

        return out


class ConvBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.1
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2

        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.norm = nn.GroupNorm(1, out_channels)  # or use LayerNorm over sequence
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return x


class ResidualConvBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        self.block = ConvBlock(channels, channels, kernel_size, dilation, dropout)

    def forward(self, x):
        return x + self.block(x)


class InceptionConvBlock(nn.Module):
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.conv3 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(channels, channels, kernel_size=7, padding=3)
        self.norm = nn.GroupNorm(1, channels)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv3(x) + self.conv5(x) + self.conv7(x)
        out = self.norm(out)
        return self.drop(self.act(out)) + x  # residual


class GatedConv(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            channels, channels * 2, kernel_size, padding=padding, dilation=dilation
        )

    def forward(self, x):
        a, b = self.conv(x).chunk(2, dim=1)
        return x + (a * torch.sigmoid(b))


class ConvSCFRegressor(nn.Module):
    def __init__(self, embedding_dim=1280, hidden_dim=256, num_layers=5, kernel_size=3):
        super().__init__()

        layers = []

        # First projection
        layers.append(nn.Conv1d(embedding_dim, hidden_dim, kernel_size=1))

        # Deep residual dilated conv stack
        for i in range(num_layers):
            dilation = 2**i  # grows exponentially
            # layers.append(ResidualConvBlock(hidden_dim, kernel_size, dilation))
            # layers.append(InceptionConvBlock(hidden_dim))
            layers.append(GatedConv(hidden_dim, kernel_size, dilation))
            # layers.append(ConvBlock(hidden_dim, hidden_dim, kernel_size, dilation))

        self.conv_stack = nn.Sequential(*layers)

        # Output projection to scalar per residue
        self.output_layer = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, x, mask=None):
        # x: [B, L, D] → [B, D, L]
        x = x.transpose(1, 2)

        x = self.conv_stack(x)  # [B, H, L]
        out = self.output_layer(x).squeeze(1)  # [B, L]

        return out


class TransformerSCFPredictor(nn.Module):
    def __init__(
        self, input_dim=1280, hidden_dim=512, output_dim=1, num_heads=8, num_layers=3
    ):
        super(TransformerSCFPredictor, self).__init__()

        self.embedding_layer = nn.Linear(input_dim, hidden_dim)  # Project 1280 → 512
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=num_heads, dim_feedforward=1024, dropout=0.1
            ),
            num_layers=num_layers,
        )
        self.output_layer = nn.Linear(hidden_dim, output_dim)  # Project 512 → 1

    def forward(self, x, mask=None):
        x = self.embedding_layer(x)  # Shape: (batch, seq_len, hidden_dim)
        x = x.permute(1, 0, 2)  # Transformer expects (seq_len, batch, hidden_dim)

        # Apply Transformer with padding mask
        if mask is not None:
            x = self.transformer(x, src_key_padding_mask=mask)

        x = x.permute(1, 0, 2)  # Back to (batch, seq_len, hidden_dim)
        x = self.output_layer(x)  # Shape: (batch, seq_len, 1)
        return x


class TransformerEncoderLayerWithRelativeBias(nn.Module):
    def __init__(
        self, d_model, nhead, dropout=0.1, max_distance=128, dim_feedforward=None
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.max_distance = max_distance

        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.rel_bias = nn.Parameter(torch.zeros(nhead, 2 * max_distance + 1))

        self.linear1 = nn.Linear(d_model, dim_feedforward or d_model * 4)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward or d_model * 4, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def _relative_position_bias(self, seq_len):
        context_position = torch.arange(seq_len)[:, None]
        memory_position = torch.arange(seq_len)[None, :]
        relative_position = memory_position - context_position  # [L, L]
        relative_position = relative_position.clamp(
            -self.max_distance, self.max_distance
        )
        bias_index = relative_position + self.max_distance
        bias = self.rel_bias[:, bias_index]  # [nhead, L, L]
        return bias.unsqueeze(0)  # [1, nhead, L, L]

    def forward(self, src, src_key_padding_mask=None):
        B, L, _ = src.shape
        rel_bias = self._relative_position_bias(L).to(src.device)  # [1, nhead, L, L]

        # Perform attention manually to insert bias
        q = src.reshape(B, L, self.nhead, -1).transpose(1, 2)  # [B, nhead, L, head_dim]
        k = src.reshape(B, L, self.nhead, -1).transpose(1, 2)
        v = k  # reuse for simplicity

        scores = (
            torch.matmul(q, k.transpose(-2, -1)) / (self.d_model // self.nhead) ** 0.5
        )  # [B, nhead, L, L]
        scores = scores + rel_bias  # inject bias

        if src_key_padding_mask is not None:
            mask = src_key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
            scores = scores.masked_fill(mask, float("-inf"))

        attn_probs = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_probs, v)  # [B, nhead, L, head_dim]
        attn_output = attn_output.transpose(1, 2).reshape(B, L, self.d_model)

        src = src + self.dropout1(attn_output)
        src = self.norm1(src)

        ff = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = src + self.dropout2(ff)
        src = self.norm2(src)

        return src


class RelativeTransformerSCFRegressor(nn.Module):
    def __init__(self, embedding_dim=1280, max_len=4096, num_layers=2):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, embedding_dim)
        self.input_norm = nn.LayerNorm(embedding_dim)

        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayerWithRelativeBias(
                    d_model=embedding_dim, nhead=8, dropout=0.1
                )
                for _ in range(num_layers)
            ]
        )

        self.output_layer = nn.Linear(embedding_dim, 1)

    def forward(self, x, mask=None):
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        x = x + self.pos_embedding(pos)
        x = self.input_norm(x)

        for layer in self.encoder_layers:
            x = layer(x, src_key_padding_mask=mask)

        out = self.output_layer(x).squeeze(-1)  # [B, L]

        # Optional debug
        if not self.training:
            with torch.no_grad():
                print(f"[DEBUG] Output std: {out.std(dim=1).mean().item():.4f}")

        return out


# class SCFTransformerRegressor(nn.Module):
#     def __init__(self, embedding_dim=1280, num_heads=8, num_layers=1, dropout=0.1): #num_layers=4
#         super(SCFTransformerRegressor, self).__init__()
#
#         self.positional_encoding = PositionalEncoding(embedding_dim, dropout)
#
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=embedding_dim,
#             nhead=num_heads,
#             dim_feedforward=embedding_dim * 4,
#             dropout=dropout,
#             batch_first=True
#         )
#
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # Output: one scalar per residue
#         self.output_layer = nn.Sequential(
#             nn.LayerNorm(embedding_dim),
#             nn.Linear(embedding_dim, 1)  # Output shape: [batch_size, seq_len, 1]
#         )
#
#     def forward(self, x, attention_mask=None):
#         """
#         x: [batch_size, seq_len, embedding_dim]
#         attention_mask: Optional mask for padding, shape [batch_size, seq_len]
#         """
#         x = self.positional_encoding(x)
#         x = self.transformer_encoder(x, src_key_padding_mask=attention_mask)
#         out = self.output_layer(x).squeeze(-1)  # Shape: [batch_size, seq_len]
#         return out


class SCFTransformerRegressor(nn.Module):
    def __init__(
        self, embedding_dim=1280, num_heads=8, num_layers=4, dropout=0.1, max_len=4096
    ):
        super(SCFTransformerRegressor, self).__init__()

        self.embedding_dim = embedding_dim
        self.max_len = max_len
        self.concat_dim = embedding_dim * 2  # for concatenated position + ESM

        # Learnable positional encoding
        self.position_embeddings = nn.Embedding(max_len, embedding_dim)

        # Project concatenated [ESM | Position] back to original dim
        self.input_proj = nn.Linear(self.concat_dim, embedding_dim)

        # Transformer encoder stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # MLP output head for per-residue SCF regression
        self.output_layer = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, x, attention_mask=None):
        """
        Args:
            x: [B, L, D] - ESM per-residue embeddings
            attention_mask: [B, L] - True where padding
        Returns:
            out: [B, L] - SCF predictions per residue
        """
        B, L, D = x.shape

        # Positional encoding
        positions = (
            torch.arange(0, L, device=x.device).unsqueeze(0).expand(B, L)
        )  # [B, L]
        pos_embed = self.position_embeddings(positions)  # [B, L, D]

        # Concatenate and project
        x = torch.cat([x, pos_embed], dim=-1)  # [B, L, 2D]
        x = self.input_proj(x)  # [B, L, D]

        # Transformer encoder
        x = self.transformer_encoder(
            x, src_key_padding_mask=attention_mask
        )  # [B, L, D]

        # Debug: check variation in transformer output across tokens
        if not self.training:
            with torch.no_grad():
                token_var = x.std(dim=1)  # std across features per token
                mean_var = token_var.mean().item()
                print(f"[DEBUG] Token-wise embedding std (avg): {mean_var:.6f}")

        # MLP regression head
        out = self.output_layer(x).squeeze(-1)  # [B, L]
        with torch.no_grad():
            pred_std = out.std(dim=1).mean().item()
            print(f"[DEBUG] Output SCF prediction std (avg): {pred_std:.6f}")
        return out


class SimpleHybrid(nn.Module):
    def __init__(self, embedding_dim=1280):
        super().__init__()
        self.pos = nn.Embedding(4096, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)
        self.attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embedding_dim, nhead=8, batch_first=True
            ),
            num_layers=1,
        )
        self.conv = nn.Conv1d(embedding_dim, 1, kernel_size=3, padding=1)

    def forward(self, x, mask=None):
        B, L, D = x.shape
        pos = self.pos(torch.arange(L, device=x.device).unsqueeze(0).expand(B, L))
        x = self.norm(x + pos)
        x = self.attn(x, src_key_padding_mask=mask)
        x = self.conv(x.transpose(1, 2)).squeeze(1)  # [B, L]
        return x


class PerResidueMLP(nn.Module):
    def __init__(self, embedding_dim=1280):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, x, mask=None):
        return self.model(x).squeeze(-1)


class BarebonesTransformerRegressor(nn.Module):
    def __init__(self, embedding_dim=1280, max_len=4096):
        super().__init__()

        self.pos_embedding = nn.Embedding(max_len, embedding_dim)
        self.pre_norm = nn.LayerNorm(embedding_dim)
        self.encoder = nn.Sequential(
            TransformerEncoderLayerWithRelativeBias(d_model=embedding_dim, nhead=8)
        )

        # self.attn = MultiHeadAttention(
        #     embed_dim=embedding_dim,
        #     num_heads=8,
        #     attention="scaled_dot_product",
        #     positional_encoding=RotaryEmbedding(dim_model=embedding_dim)
        # )

        # self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.to_scalar = nn.Linear(embedding_dim, 1)

    def forward(self, x, mask=None):
        """
        x: [B, L, D] ESM per-residue embeddings
        mask: [B, L] boolean mask (True = padding)
        Returns: [B, L] SCF values
        """
        B, L, _ = x.shape

        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        x = x + self.pos_embedding(pos)  # Add position
        x = self.pre_norm(x)  # Normalize input

        x = self.encoder(x, src_key_padding_mask=mask)  # [B, L, D]
        # x = self.attn(x, src_key_padding_mask=mask)  # [B, L, D]
        out = self.to_scalar(x).squeeze(-1)  # [B, L]

        # Optional debug
        if not self.training:
            with torch.no_grad():
                feat_std = x.std(dim=-1).mean().item()
                out_std = out.std(dim=1).mean().item()
                print(
                    f"[DEBUG] Feature std per token: {feat_std:.4f} | Output std per token: {out_std:.4f}"
                )

        return out


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=8192):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pos = torch.arange(0, max_len).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model)
        )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div_term)  # even positions
        pe[:, 1::2] = torch.cos(pos * div_term)  # odd positions
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]

        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [batch_size, seq_len, embedding_dim]
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class LSTM_SCFPredictor(nn.Module):
    def __init__(self, input_dim=1280, hidden_dim=512, output_dim=1, num_layers=2):
        super(LSTM_SCFPredictor, self).__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)  # BiLSTM doubles hidden size
        self.fc2 = nn.Linear(hidden_dim, output_dim)  # BiLSTM doubles hidden size

    def forward(self, x, mask=None):
        lengths = (mask == 0).sum(dim=1)
        # Pack padded sequence to ignore padding in LSTM
        x_packed = rnn_utils.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # Forward through LSTM
        x_packed, _ = self.lstm(x_packed)

        # Unpack to get back original shape
        x_unpacked, _ = rnn_utils.pad_packed_sequence(x_packed, batch_first=True)

        x_unpacked = self.dropout(x_unpacked)
        # Pass through fully connected layer
        x_unpacked = self.fc1(x_unpacked)  # Shape: (batch_size, seq_len, 1)
        x_out = self.fc2(x_unpacked)  # Shape: (batch_size, seq_len, 1)

        return x_out


class TransformerLSTM_SCFPredictor(nn.Module):
    def __init__(
        self,
        input_dim=1280,
        hidden_dim=512,
        output_dim=1,
        num_heads=8,
        num_layers=3,
        lstm_layers=2,
    ):
        super(TransformerLSTM_SCFPredictor, self).__init__()

        # Projection layer to reduce input dimension before Transformer
        self.embedding_layer = nn.Linear(input_dim, hidden_dim)

        # Transformer Encoder
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=num_heads, dim_feedforward=1024, dropout=0.1
            ),
            num_layers=num_layers,
        )

        # BiLSTM for sequence refinement
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        # Fully connected output layer
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim), nn.ReLU()  # Ensure non-linearity
        )

    def forward(self, x, mask=None):
        """
        x: Input embeddings (batch_size, seq_len, 1280)
        lengths: True sequence lengths (batch_size,)
        mask: Padding mask (batch_size, seq_len) -> (batch_size, 1, seq_len) for Transformer
        """
        lengths = (mask == 0).sum(dim=1)
        # Pass through the embedding projection layer
        x = self.embedding_layer(x)  # Shape: (batch_size, seq_len, hidden_dim)

        # Transformer expects (seq_len, batch, hidden_dim), so we permute
        x = x.permute(1, 0, 2)  # Shape: (seq_len, batch_size, hidden_dim)

        # Apply Transformer Encoder (ignoring padded tokens if mask is provided)
        if mask is not None:
            mask = mask.unsqueeze(
                1
            )  # Shape: (batch_size, 1, seq_len) -> Required for Transformer
            x = self.transformer(x, src_key_padding_mask=mask.squeeze(1))
        else:
            x = self.transformer(x)

        # Convert back to (batch_size, seq_len, hidden_dim)
        x = x.permute(1, 0, 2)

        # Pack sequences for LSTM (only if lengths are provided)
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )

        # Apply BiLSTM
        x, _ = self.lstm(x)

        # Unpack sequences after LSTM
        if lengths is not None:
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True)

        # Fully connected output layer
        x = self.fc(x)  # Shape: (batch_size, seq_len, 1)

        return x
