import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Embed import DataEmbedding_inverted


# =========================
# (a) Temporal Block (TCN)
# =========================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        conv1 = nn.utils.weight_norm(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        )
        conv2 = nn.utils.weight_norm(
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        )

        self.net = nn.Sequential(
            conv1, Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout),
            conv2, Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return out + res


class TemporalConvBranch(nn.Module):
    """
    Per-variable TCN along time axis.
    Input:  x_enc [B, L, N]
    Output: [B, N, d_model]
    """
    def __init__(self, d_model, levels=4, hidden=32, kernel_size=3, dropout=0.1):
        super().__init__()
        blocks = []
        in_ch = 1
        ch = hidden
        for i in range(levels):
            blocks.append(
                TemporalBlock(in_ch, ch, kernel_size=kernel_size, dilation=2**i, dropout=dropout)
            )
            in_ch = ch
        self.tcn = nn.Sequential(*blocks)
        self.linear = nn.Linear(hidden, d_model)

    def forward(self, x_enc):
        B, L, N = x_enc.shape
        x = x_enc.permute(0, 2, 1).contiguous()   # [B, N, L]
        x = x.view(B * N, 1, L)                   # [B*N, 1, L]
        feat = self.tcn(x)                        # [B*N, hidden, L]
        feat_last = feat[:, :, -1]                # [B*N, hidden]
        out = self.linear(feat_last)              # [B*N, d_model]
        out = out.view(B, N, -1)                  # [B, N, d_model]
        return out


# =========================
# (c) RCauto-Attention
# =========================
class ConvQKV(nn.Module):
    def __init__(self, d_model, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.q = nn.Conv1d(d_model, d_model, kernel_size, padding=pad)
        self.k = nn.Conv1d(d_model, d_model, kernel_size, padding=pad)
        self.v = nn.Conv1d(d_model, d_model, kernel_size, padding=pad)

    def forward(self, x):
        # x: [B, S, D] -> conv expects [B, D, S]
        x_ = x.transpose(1, 2)
        q = self.q(x_).transpose(1, 2)
        k = self.k(x_).transpose(1, 2)
        v = self.v(x_).transpose(1, 2)
        return q, k, v


class RCAutoCorrelation(nn.Module):
    def __init__(self, d_model, n_heads, factor=1.0, attn_drop=0.1, conv_kernel=3):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.factor = factor
        self.attn_drop = nn.Dropout(attn_drop)

        self.conv_qkv = ConvQKV(d_model, kernel_size=conv_kernel)
        self.out_proj = nn.Linear(d_model, d_model)

    def _topk_delays(self, corr_mean, S):
        k = max(1, int(self.factor * math.log(S + 1)))
        vals, idx = torch.topk(corr_mean, k=min(k, S), dim=-1)
        return idx, vals

    def forward(self, x):
        """
        x: [B, S, D]
        return: [B, S, D]
        """
        B, S, D = x.shape

        q, k, v = self.conv_qkv(x)

        q = q.view(B, S, self.n_heads, self.d_head).permute(0, 2, 3, 1)  # [B,H,dh,S]
        k = k.view(B, S, self.n_heads, self.d_head).permute(0, 2, 3, 1)
        v = v.view(B, S, self.n_heads, self.d_head).permute(0, 2, 3, 1)

        qf = torch.fft.rfft(q, dim=-1)
        kf = torch.fft.rfft(k, dim=-1)
        corr = torch.fft.irfft(qf * torch.conj(kf), n=S, dim=-1)  # [B,H,dh,S]

        corr_mean = corr.mean(dim=(0, 1, 2))  # [S]
        delays, delay_scores = self._topk_delays(corr_mean, S)

        weights = torch.softmax(delay_scores, dim=0)
        weights = self.attn_drop(weights)

        out = 0.0
        for i in range(delays.numel()):
            tau = int(delays[i].item())
            rolled = torch.roll(v, shifts=tau, dims=-1)
            out = out + weights[i] * rolled

        out = out.permute(0, 3, 1, 2).contiguous().view(B, S, D)
        out = self.out_proj(out)
        return out


# =========================
# (b) KAN-like FFN
# =========================
class RBFActivation(nn.Module):
    def __init__(self, n_basis=16):
        super().__init__()
        self.n_basis = n_basis
        self.centers = nn.Parameter(torch.linspace(-1.5, 1.5, n_basis))
        self.log_width = nn.Parameter(torch.zeros(n_basis))
        self.coeff = nn.Parameter(torch.zeros(n_basis))

    def forward(self, x):
        x_ = torch.tanh(x)
        xb = x_.unsqueeze(-1)

        c = self.centers.view(*([1] * (xb.dim() - 1)), self.n_basis)
        w = (torch.exp(self.log_width) + 1e-6).view(*([1] * (xb.dim() - 1)), self.n_basis)

        basis = torch.exp(-((xb - c) / w) ** 2)
        coeff = self.coeff.view(*([1] * (xb.dim() - 1)), self.n_basis)
        return (basis * coeff).sum(dim=-1)


class KANFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1, n_basis=16):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.kan_act = RBFActivation(n_basis=n_basis)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.fc1(x)
        x = self.kan_act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


# =========================
# Right-branch Encoder
# =========================
class TautoKANLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, factor=1.0, dropout=0.1,
                 conv_kernel=3, kan_basis=16):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RCAutoCorrelation(
            d_model=d_model,
            n_heads=n_heads,
            factor=factor,
            attn_drop=dropout,
            conv_kernel=conv_kernel
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = KANFeedForward(d_model, d_ff, dropout=dropout, n_basis=kan_basis)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop1(self.attn(self.norm1(x)))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class RightBranchEncoder(nn.Module):
    def __init__(self, e_layers, d_model, n_heads, d_ff, factor=1.0, dropout=0.1,
                 conv_kernel=3, kan_basis=16):
        super().__init__()
        self.layers = nn.ModuleList([
            TautoKANLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                factor=factor,
                dropout=dropout,
                conv_kernel=conv_kernel,
                kan_basis=kan_basis
            )
            for _ in range(e_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


# =========================
# Full Model (Dual-Branch)
# =========================
class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )

        # left branch
        tcn_levels = getattr(configs, "tcn_levels", 4)
        tcn_hidden = getattr(configs, "tcn_hidden", 32)
        tcn_kernel = getattr(configs, "tcn_kernel", 3)
        self.left_branch = TemporalConvBranch(
            d_model=configs.d_model,
            levels=tcn_levels,
            hidden=tcn_hidden,
            kernel_size=tcn_kernel,
            dropout=configs.dropout
        )

        # right branch
        conv_kernel = getattr(configs, "rcauto_conv_kernel", 3)
        kan_basis = getattr(configs, "kan_basis", 16)
        self.right_branch = RightBranchEncoder(
            e_layers=configs.e_layers,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            factor=configs.factor,
            dropout=configs.dropout,
            conv_kernel=conv_kernel,
            kan_basis=kan_basis
        )

        if self.task_name in ["long_term_forecast", "short_term_forecast"]:
            self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)
        elif self.task_name in ["imputation", "anomaly_detection"]:
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        elif self.task_name == "classification":
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.enc_in, configs.num_class)
        else:
            raise ValueError(f"Unsupported task_name: {self.task_name}")

    def _normalize(self, x_enc):
        means = x_enc.mean(1, keepdim=True).detach()
        x = x_enc - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev
        return x, means, stdev

    # ========= 核心修改：right[:, :N, :] 对齐 token =========
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc, means, stdev = self._normalize(x_enc)
        B, L, N = x_enc.shape

        emb = self.enc_embedding(x_enc, x_mark_enc)
        left = self.left_branch(x_enc)
        right = self.right_branch(emb)

        right = right[:, :N, :]
        fused = left + right

        dec_out = self.projection(fused).permute(0, 2, 1)[:, :, :N]  # [B, pred_len, N]
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        x_enc, means, stdev = self._normalize(x_enc)
        B, L, N = x_enc.shape

        emb = self.enc_embedding(x_enc, x_mark_enc)
        left = self.left_branch(x_enc)
        right = self.right_branch(emb)

        right = right[:, :N, :]
        fused = left + right

        dec_out = self.projection(fused).permute(0, 2, 1)[:, :, :N]
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        x_enc, means, stdev = self._normalize(x_enc)
        B, L, N = x_enc.shape

        emb = self.enc_embedding(x_enc, None)
        left = self.left_branch(x_enc)
        right = self.right_branch(emb)

        right = right[:, :N, :]
        fused = left + right

        dec_out = self.projection(fused).permute(0, 2, 1)[:, :, :N]
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        emb = self.enc_embedding(x_enc, None)
        right = self.right_branch(emb)

        N = x_enc.shape[2]
        right = right[:, :N, :]

        output = self.act(right)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ["long_term_forecast", "short_term_forecast"]:
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        if self.task_name == "imputation":
            return self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        if self.task_name == "anomaly_detection":
            return self.anomaly_detection(x_enc)
        if self.task_name == "classification":
            return self.classification(x_enc, x_mark_enc)
        return None
