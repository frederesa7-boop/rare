"""A3-E / A4 / A4.5 envelope: dual-path attention with equivariant location-scale output.

Architecture (boss spec 2026-07-11, no shortcuts — REAL attention, gate weights exported):
  local path   recent 64 log-ratio steps per variable -> 8x8 patches -> embed+pos ->
               2-layer TransformerEncoder (temporal self-attention, channel-independent)
  memory path  exponential history segments (64..16384, cropped) -> per-segment tokens
               [median, iqr, q01, q99, slope, delta, volatility, valid_frac, log_age,
                log_dur] -> nn.MultiheadAttention cross-attention with the local encoding
               as the query (\"which past normal regime does NOW look like\")
  trend expert MLP over the segment-slope profile + recent slope
  fusion       softmax gate over [local, regime, trend] experts (weights logged per stream)
  output       STRICTLY equivariant: anchor m,s = median/IQR of the trailing 1024 steps
               (log-ratio space, per variable, causal); network predicts a standardized
               positive offset u~ = softplus(.); envelope pred_log = m + s * u~.
               Affine shifts of the data provably cancel in (features, target) — which is
               WHY pure affine augmentation is a no-op for this model and A4.5 only adds
               trend + corruption episodes.

Variants: a3e (base) | a4 (+context dropout 20/20/60, per-branch aux pinball, multi-horizon
aux heads h in {1,4,16}) | a45 (a4 + trend augmentation + G2-style corruption episodes:
corrupted recent context, clean target — forces memory reliance).

Training: normal fit prefix only, fixed FIXED_EPOCHS, GPU mini-batches, seed passed in.
Test time: weights FROZEN; adaptation comes only from window/anchor content (in-context).
v1 admission: all past history is trusted (shadow-buffer promotion is R20-4).
"""
from __future__ import annotations

import numpy as np

RECENT = 64
PATCH = 8
SEG_BOUNDS = (64, 128, 256, 512, 1024, 2048, 4096, 16384)  # segment j covers [t-hi, t-lo)
N_SEG = len(SEG_BOUNDS) - 0  # tokens = pairs (lo,hi) below
SEG_PAIRS = tuple(zip((64,) + SEG_BOUNDS[:-1], SEG_BOUNDS))  # 7 pairs
ANCHOR_W = 1024
TOKEN_F = 10
FIXED_EPOCHS = 30
Q_ENV = 0.99
STRIDE = 64          # memory tokens / anchors refreshed every STRIDE steps at test time
BATCH = 4096


def seg_token(seg: np.ndarray, age: float, dur: float) -> np.ndarray:
    """[L, d] segment (log-ratio space) -> [d, TOKEN_F] token features."""
    d = seg.shape[1]
    if len(seg) < 4:
        out = np.zeros((d, TOKEN_F), np.float32)
        out[:, 8] = np.log1p(age)
        out[:, 9] = np.log1p(max(dur, 1))
        return out
    fin = np.isfinite(seg)
    segf = np.where(fin, seg, np.nan)
    med = np.nanmedian(segf, 0)
    q75 = np.nanquantile(segf, 0.75, 0)
    q25 = np.nanquantile(segf, 0.25, 0)
    q01 = np.nanquantile(segf, 0.01, 0)
    q99 = np.nanquantile(segf, 0.99, 0)
    n = len(seg)
    x = np.arange(n) - (n - 1) / 2.0
    xc = np.nan_to_num(segf - np.nanmean(segf, 0))
    slope = (x[:, None] * xc).sum(0) / max((x * x).sum(), 1e-9)
    delta = np.nan_to_num(segf[-1] - segf[0])
    vol = np.nanstd(np.diff(segf, axis=0), axis=0)
    valid = fin.mean(0)
    tok = np.stack([med, q75 - q25, q01, q99, slope * n, delta, vol, valid,
                    np.full(d, np.log1p(age)), np.full(d, np.log1p(max(dur, 1)))], 1)
    return np.nan_to_num(tok, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_anchor(y: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal robust anchor from [t-ANCHOR_W, t): per-var (m, s) in log-ratio space."""
    seg = y[max(t - ANCHOR_W, 0):t]
    fin = np.isfinite(seg)
    segf = np.where(fin, seg, np.nan)
    m = np.nanmedian(segf, 0)
    q75 = np.nanquantile(segf, 0.75, 0)
    q25 = np.nanquantile(segf, 0.25, 0)
    s = np.maximum(q75 - q25, 1e-3)
    return (np.nan_to_num(m).astype(np.float32), np.nan_to_num(s, nan=1.0).astype(np.float32))


def build_tokens(y: np.ndarray, t: int) -> np.ndarray:
    """[N_tok, d, TOKEN_F] memory tokens for time t (all causal)."""
    toks = []
    for lo, hi in SEG_PAIRS:
        s0, s1 = max(t - hi, 0), t - lo
        if s1 <= s0 + 2:
            toks.append(seg_token(np.empty((0, y.shape[1])), (lo + hi) / 2, 0))
        else:
            toks.append(seg_token(y[s0:s1], (lo + hi) / 2, s1 - s0))
    return np.stack(toks, 0)  # [S, d, F]


class A3EModel:
    """Torch dual-path model, channel-independent (samples = (t, var) pairs)."""

    def __init__(self, hidden: int, seed: int, lr: float, variant: str,
                 mode: str = "dual"):
        import torch
        from torch import nn

        torch.manual_seed(int(seed))
        torch.set_num_threads(2)
        self.torch = torch
        self.variant = variant
        self.mode = mode          # "dual" | "local" (local-only: no memory/trend experts)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        h = int(hidden)
        n_patch = RECENT // PATCH
        self.embed_l = nn.Linear(PATCH, h)
        self.pos_l = nn.Parameter(torch.zeros(1, n_patch, h))
        lay = nn.TransformerEncoderLayer(d_model=h, nhead=4, dim_feedforward=2 * h,
                                         batch_first=True, dropout=0.0)
        self.enc_l = nn.TransformerEncoder(lay, num_layers=2)
        self.embed_m = nn.Linear(TOKEN_F, h)
        self.xattn = nn.MultiheadAttention(h, num_heads=4, batch_first=True)
        if mode == "dual2":
            # clean two-expert fusion: no trend branch, no dead logit; gate is
            # a strict softmax over [local, memory] only.
            self.gate = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(),
                                      nn.Linear(h, 2))
        else:
            self.trend = nn.Sequential(nn.Linear(len(SEG_PAIRS) + 1, h), nn.ReLU(),
                                       nn.Linear(h, h))
            self.gate = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, 3))
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.head_l = nn.Linear(h, 1)      # A4 aux: local-only
        self.head_m = nn.Linear(h, 1)      # A4 aux: memory-only
        self.head_hz = nn.Linear(h, 2)     # A4 aux: horizons 4, 16
        mods = [self.embed_l, self.enc_l, self.embed_m, self.xattn,
                self.gate, self.head, self.head_l, self.head_m, self.head_hz]
        if mode != "dual2":
            mods.append(self.trend)
        params = [self.pos_l]
        for m in mods:
            m.to(self.dev)
            params += list(m.parameters())
        self.pos_l.data = self.pos_l.data.to(self.dev)
        self.opt = torch.optim.Adam(params, lr=float(lr))
        self.gate_sum = np.zeros(3)
        self.gate_n = 0

    def _experts(self, rz, tok, drop_local=None, drop_mem=None, drop_expert=None):
        """rz [B, RECENT] standardized recent; tok [B, S, F] standardized tokens.

        drop_expert in {None, 'local', 'regime', 'trend'} zeroes that expert vector
        at fusion (intervention test — gates recomputed on the zeroed input).
        """
        t = self.torch
        B = rz.shape[0]
        p = rz.reshape(B, RECENT // PATCH, PATCH)
        if drop_local is not None:
            p = p * drop_local[:, None, None]
            p = t.cat([p[:, :-1], rz.reshape(B, -1, PATCH)[:, -1:]], dim=1)  # keep last patch
        z = self.enc_l(self.embed_l(p) + self.pos_l)
        h_l = z.mean(1)
        if self.mode == "local":
            g = t.zeros(B, 3, device=rz.device)
            g[:, 0] = 1.0
            return h_l, h_l, h_l * 0, g, None
        mtok = self.embed_m(tok)
        if drop_mem is not None:
            mtok = mtok * drop_mem[:, None, None]
        h_r, attn_w = self.xattn(h_l[:, None], mtok, mtok, need_weights=True)
        h_r = h_r[:, 0]
        if self.mode == "dual2":
            if drop_expert == "local":
                h_l = h_l * 0
            elif drop_expert == "regime":
                h_r = h_r * 0
            g = t.softmax(self.gate(t.cat([h_l, h_r], 1)), dim=1)
            h = g[:, 0:1] * h_l + g[:, 1:2] * h_r
            gpad = t.cat([g, t.zeros(g.shape[0], 1, device=g.device)], dim=1)
            return h, h_l, h_r, gpad, attn_w
        slopes = tok[:, :, 4]
        rec_slope = (rz[:, -8:].mean(1) - rz[:, :8].mean(1))[:, None]
        h_t = self.trend(t.cat([slopes, rec_slope], 1))
        if drop_expert == "local":
            h_l = h_l * 0
        elif drop_expert == "regime":
            h_r = h_r * 0
        elif drop_expert == "trend":
            h_t = h_t * 0
        elif drop_expert == "memoryonly":
            # strict memory-only ablation of the trend-free main model:
            # same 3-logit gate/architecture, but BOTH local and trend zeroed.
            h_l = h_l * 0
            h_t = h_t * 0
        g = t.softmax(self.gate(t.cat([h_l, h_r, h_t], 1)), dim=1)
        h = g[:, 0:1] * h_l + g[:, 1:2] * h_r + g[:, 2:3] * h_t
        return h, h_l, h_r, g, attn_w

    @staticmethod
    def _pin(pred, target, q, torch):
        err = target - pred
        return torch.maximum(q * err, (q - 1.0) * err)

    def fit(self, RZ, TOK, U, U4, U16, epochs=FIXED_EPOCHS):
        """RZ [N,RECENT], TOK [N,S,F], U [N] standardized targets (+horizon aux)."""
        t = self.torch
        N = len(RZ)
        g = t.Generator().manual_seed(0)
        rng = np.random.default_rng(0)
        last = float("nan")
        for _ in range(int(epochs)):
            perm = t.randperm(N, generator=g).numpy()
            tot = nb = 0
            for i in range(0, N, BATCH):
                idx = perm[i:i + BATCH]
                rz_np, tok_np = RZ[idx].copy(), TOK[idx].copy()
                u_np, u4_np, u16_np = U[idx].copy(), U4[idx].copy(), U16[idx].copy()
                if self.variant == "a45":
                    rz_np, tok_np, u_np, u4_np, u16_np = _augment(
                        rz_np, tok_np, u_np, u4_np, u16_np, rng)
                elif self.variant == "epi":
                    rz_np, tok_np, u_np = _augment_epi(rz_np, tok_np, u_np, rng)
                rz = t.as_tensor(rz_np, dtype=t.float32, device=self.dev)
                tok = t.as_tensor(tok_np, dtype=t.float32, device=self.dev)
                u = t.as_tensor(u_np, dtype=t.float32, device=self.dev)
                dl = dm = None
                if self.variant in ("a4", "a45"):
                    r = rng.random(len(idx))
                    dl = t.as_tensor((r >= 0.2).astype(np.float32), device=self.dev)
                    dm = t.as_tensor(((r < 0.2) | (r >= 0.4)).astype(np.float32),
                                     device=self.dev)
                h, h_l, h_r, gate, _ = self._experts(
                    rz, tok, dl, dm, drop_expert=getattr(self, "train_drop", None))
                import torch.nn.functional as F
                pred = F.softplus(self.head(h)[:, 0])
                loss = self._pin(pred, u, Q_ENV, t).mean()
                if self.variant in ("a4", "a45"):
                    pl = F.softplus(self.head_l(h_l)[:, 0])
                    pm = F.softplus(self.head_m(h_r)[:, 0])
                    loss = loss + 0.3 * self._pin(pl, u, Q_ENV, t).mean() \
                                + 0.3 * self._pin(pm, u, Q_ENV, t).mean()
                    hz = F.softplus(self.head_hz(h))
                    u4 = t.as_tensor(u4_np, dtype=t.float32, device=self.dev)
                    u16 = t.as_tensor(u16_np, dtype=t.float32, device=self.dev)
                    m4, m16 = t.isfinite(u4), t.isfinite(u16)
                    if m4.any():
                        loss = loss + 0.2 * self._pin(hz[m4, 0], u4[m4], Q_ENV, t).mean()
                    if m16.any():
                        loss = loss + 0.2 * self._pin(hz[m16, 1], u16[m16], Q_ENV, t).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                tot += float(loss.detach().cpu())
                nb += 1
            last = tot / max(nb, 1)
        return last

    def predict_u(self, RZ, TOK, drop_expert=None):
        """Also accumulates softmax gates AND effective contributions g_i*||h_i||
        (the boss's point: gate weight alone conflates with branch norms)."""
        t = self.torch
        import torch.nn.functional as F
        outs = []
        with t.no_grad():
            for i in range(0, len(RZ), BATCH):
                rz = t.as_tensor(RZ[i:i + BATCH], dtype=t.float32, device=self.dev)
                tok = t.as_tensor(TOK[i:i + BATCH], dtype=t.float32, device=self.dev)
                h, h_l, h_r, gate, _ = self._experts(rz, tok, drop_expert=drop_expert)
                self.gate_sum += gate.mean(0).cpu().numpy()
                self.gate_n += 1
                if not hasattr(self, "eff_sum"):
                    self.eff_sum = np.zeros(3)
                if self.mode == "dual":
                    slopes = tok[:, :, 4]
                    rec_slope = (rz[:, -8:].mean(1) - rz[:, :8].mean(1))[:, None]
                    h_t = self.trend(t.cat([slopes, rec_slope], 1))
                    eff = t.stack([gate[:, 0] * h_l.norm(dim=1),
                                   gate[:, 1] * h_r.norm(dim=1),
                                   gate[:, 2] * h_t.norm(dim=1)], 1)
                    self.eff_sum += eff.mean(0).cpu().numpy()
                outs.append(F.softplus(self.head(h)[:, 0]).cpu().numpy())
        return np.concatenate(outs)


def _standardize(y_win, tok, m, s):
    """Standardize recent window and token level-features by the anchor (equivariance)."""
    rz = (y_win - m[:, None]) / s[:, None]                      # [d, RECENT]
    tokz = tok.copy()                                            # [S, d, F]
    for j in (0, 2, 3):                                          # med, q01, q99: (x-m)/s
        tokz[:, :, j] = (tokz[:, :, j] - m[None, :]) / s[None, :]
    for j in (1, 4, 5, 6):                                       # iqr, slope, delta, vol: /s
        tokz[:, :, j] = tokz[:, :, j] / s[None, :]
    return np.nan_to_num(rz, nan=0.0), np.nan_to_num(tokz, nan=0.0)


def _augment_epi(rz, tokz, u, rng):
    """Episodic regime augmentation (variant 'epi'): teaches conditioning the anchor
    CANNOT absorb. Location/scale/volatility regimes are identity under the strict
    equivariant anchor (proven), so episodes vary DISTRIBUTION SHAPE instead:
      tail-warp  u' = sign(u)|u|^gamma applied consistently to context, tokens, target
      periodic   consistent additive sinusoid across context and target
    The memory tokens' (q01,q99,IQR) then carry the regime info the head needs to
    place the q0.99 band — the model must READ memory to win these episodes."""
    B = len(rz)
    mode = rng.random(B)
    tw = mode < 0.5
    if tw.any():
        g = rng.uniform(0.7, 1.4, B).astype(np.float32)
        for i in np.where(tw)[0]:
            gi = g[i]
            rz[i] = np.sign(rz[i]) * np.abs(rz[i]) ** gi
            u[i] = np.sign(u[i]) * np.abs(u[i]) ** gi
            for j in (0, 1, 2, 3):   # level/iqr/q01/q99 features warp consistently
                tokz[i, :, j] = np.sign(tokz[i, :, j]) * np.abs(tokz[i, :, j]) ** gi
    pe = (mode >= 0.5) & (mode < 0.8)
    for i in np.where(pe)[0]:
        A = rng.uniform(0.5, 2.0)
        P = rng.uniform(16, 256)
        ph = rng.uniform(0, 6.283)
        t_ax = np.arange(RECENT, dtype=np.float32) - RECENT
        rz[i] += A * np.sin(6.283 * t_ax / P + ph)
        u[i] += A * np.sin(ph)          # target sits at t=0 of the causal axis
    return rz, tokz, u


def _augment(rz, tokz, u, u4, u16, rng):
    """A4.5: trend + corruption on STANDARDIZED features (affine is a no-op by design)."""
    B = len(rz)
    mode = rng.random(B)
    # trend: add slope c*t across recent window; adjust token slopes; target shifts c*RECENT/2
    c = rng.uniform(-0.02, 0.02, B).astype(np.float32)
    tr = mode < 0.3
    if tr.any():
        ramp = np.arange(RECENT, dtype=np.float32) - RECENT
        rz[tr] += c[tr, None] * ramp[None, :]
        tokz[tr, :, 4] += c[tr, None] * 64
        u[tr] += 0.0  # target at t: ramp value 0 at t (causal ramp anchored at t)
    # corruption: spike/freeze/bias on recent context ONLY (target + tokens stay clean)
    co = (mode >= 0.3) & (mode < 0.6)
    idx = np.where(co)[0]
    for i in idx:
        k = rng.integers(0, 3)
        if k == 0:
            s0 = rng.integers(0, RECENT - 8)
            rz[i, s0:s0 + rng.integers(3, 8)] += rng.choice([-1, 1]) * rng.uniform(5, 15)
        elif k == 1:
            s0 = rng.integers(0, RECENT - 16)
            rz[i, s0:s0 + 16] = rz[i, s0]
        else:
            rz[i, -16:] += rng.choice([-1, 1]) * rng.uniform(2, 5)
    return rz, tokz, u, u4, u16
