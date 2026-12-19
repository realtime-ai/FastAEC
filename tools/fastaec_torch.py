"""FastAEC TDE+LP frontend as an exportable, stateful per-frame PyTorch module.

Pipeline: 512-pt / hop-160 sqrt-Hann WOLA -> neural time-delay estimation (TDE) -> delay
alignment -> neural step-size controlled 4-tap frequency-domain NLMS (LP) -> optional
post-processing (16-tap tail canceller + residual echo suppressor) -> synthesis.

Everything is plain tensor math (MatMul-based real DFT, hand-written GRU cells, torch.where
instead of data-dependent control flow) so it exports to a portable ONNX graph.
Host responsibilities per 10 ms frame: int16 <-> float (x / 32768, rint/clip), the far-end
silence hang-over (far_active), and feeding output states back as next inputs.
"""
import math
import os
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N, HOP, NB, ND = 512, 160, 257, 100
H_LP, NG, TAPS = 32, 64, 4
TAIL = 16
BANDS = [13, 26, 38, 51, 64, 77, 90, 102, 115, 128, 141, 154, 166, 179, 192, 205]


def _bits(u):
    return struct.unpack('<f', struct.pack('<I', u))[0]


ALPHA, BETA, EPS = _bits(0x3f79999a), _bits(0x3cccccc0), _bits(0x322bcc77)

# post_params layout (zeros => post-processing off except where noted)
POST_KEYS = ['tail_mu', 'res_on', 'kappa', 'floor', 'decay', 'dt_pow', 'coh_th', 'leak_smooth', 'leak0', 'release']


def post_params(preset='off'):
    """Post-processing presets: 'off' | 'light' | 'medium' | 'strong'."""
    base = dict(tail_mu=0.0, res_on=0.0, kappa=2.0, floor=10 ** (-18 / 20), decay=math.exp(-0.01 / 0.16),
                dt_pow=2.0, coh_th=0.7, leak_smooth=0.98, leak0=0.1, release=0.4)
    p = {'off': {}, 'light': dict(tail_mu=0.5, res_on=1.0, kappa=2.0, floor=10 ** (-18 / 20), dt_pow=2.0),
         'medium': dict(tail_mu=0.5, res_on=1.0, kappa=4.0, floor=10 ** (-24 / 20), dt_pow=4.0),
         'strong': dict(tail_mu=0.5, res_on=1.0, kappa=8.0, floor=10 ** (-30 / 20), dt_pow=4.0)}[preset]
    base.update(p)
    return np.array([base[k] for k in POST_KEYS], np.float32)


# state tensors: name -> (shape, dtype); flags = [started, tde_init, tde_skip, tde_stable, tde_argmax]
STATE_SPEC = {
    'io': ((2, N), torch.float32),             # mic / ref analysis buffers (last 512 samples)
    'ola': ((N,), torch.float32),              # overlap-add accumulator
    'flags': ((5,), torch.int32),
    'tde_stats': ((4, 16), torch.float32),     # mx, my, vx, vy
    'tde_maps': ((3, 16, ND), torch.float32),  # centred far history, 1/sigma_x history, correlation C (col 99 = now)
    'tde_vec': ((16 + ND + 1,), torch.float32),  # GRU h | previous output | confidence
    'hist': ((ND, 2 * NB), torch.float32),     # far-end spectra, row 99 = newest  [re | im]
    'lp_xw': ((2, TAPS, 2 * NB), torch.float32),  # LP far history (tap 3 = newest) and filter
    'lp_h': ((NG, H_LP), torch.float32),       # LP GRU state per frequency group
    'post_xd': ((TAIL + TAPS, 2 * NB), torch.float32),  # aligned-reference delay line for the tail taps
    'post_t': ((TAIL, 2 * NB), torch.float32),  # tail filter
    'post_s': ((9, NB), torch.float32),        # Shat, See, Syy, Shh, Syh_re, Syh_im, Ln, Ld, Gp
}
STATE_NAMES = list(STATE_SPEC)


def initial_state():
    s = {k: torch.zeros(shape, dtype=dt) for k, (shape, dt) in STATE_SPEC.items()}
    s['flags'][4] = -1
    s['post_s'][8] = 1.0
    return s


def _cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


def _split(x):
    return x[..., :NB], x[..., NB:]


def _join(r, i):
    return torch.cat([r, i], -1)


class TDENet(nn.Module):
    """TDE network: features[16,100] + levels[2] + GRU h[16] + prev[100] -> probs, h', conf."""

    def __init__(self, W):
        super().__init__()
        g = lambda off, n: torch.tensor(W[off // 4: off // 4 + n].copy())
        self.w1 = nn.Parameter(g(0x14ec0, 24 * 16 * 5).view(24, 16, 5), requires_grad=False)
        self.b1 = nn.Parameter(g(0x14e60, 24), requires_grad=False)
        self.w2 = nn.Parameter(g(0x16d40, 24 * 24 * 5).view(24, 24, 5), requires_grad=False)
        self.b2 = nn.Parameter(g(0x16ce0, 24), requires_grad=False)
        self.slopes = nn.Parameter(torch.tensor([W[0x16cc0 // 4], W[0x19a40 // 4]]), requires_grad=False)
        self.w_out = nn.Parameter(g(0x19a80, 24), requires_grad=False)
        self.b_out = nn.Parameter(torch.tensor(W[0x19a60 // 4]), requires_grad=False)
        self.w_ih = nn.Parameter(g(0x13ae0, 48 * 26).view(48, 26), requires_grad=False)
        self.w_hh = nn.Parameter(g(0x12ee0, 48 * 16).view(48, 16), requires_grad=False)
        self.b_ih = nn.Parameter(g(0x12e20, 48), requires_grad=False)
        self.b_hh = nn.Parameter(g(0x12d60, 48), requires_grad=False)
        self.gate_w = nn.Parameter(g(0x12d20, 16), requires_grad=False)
        self.gate_b = nn.Parameter(torch.tensor(W[0x12d00 // 4]), requires_grad=False)

    def forward(self, feat, levels, h, prev, first):
        """feat [16,100], levels [2], h [16], prev [100], first: bool scalar tensor (no previous output)."""
        x = feat.unsqueeze(0)
        h1 = F.conv1d(x, self.w1, self.b1, padding=2)
        h1 = torch.where(h1 < 0, h1 * self.slopes[0], h1)
        h2 = F.conv1d(h1, self.w2, self.b2, padding=2)[0]
        h2 = torch.where(h2 < 0, h2 * self.slopes[1], h2)                    # [24, 100]
        logits = (self.w_out @ h2 + self.b_out) * 8.0
        e = torch.exp(logits - logits.max())
        p = e * (1.0 / (e.sum() + 1e-20))
        means = h2.sum(1) * 0.01
        xin = torch.cat([means, levels])
        gi = self.w_ih @ xin + self.b_ih
        gh = self.w_hh @ h + self.b_hh
        r = torch.sigmoid(gi[:16] + gh[:16])
        z = torch.sigmoid(gi[16:32] + gh[16:32])
        n = torch.tanh(gi[32:] + r * gh[32:])
        h_new = z * (h - n) + n
        a = torch.sigmoid(self.gate_w @ h_new + self.gate_b)
        o = (1 - a) * prev + a * p
        o = o * (1.0 / (o.sum() + 1e-8))
        out = torch.where(first, p, o)
        return out, h_new


class LPNet(nn.Module):
    """LP step-size network: features[6,257] + GRU h[64,32] -> mu[257], lambda[257], h'."""

    def __init__(self, W):
        super().__init__()
        g = lambda off, n: torch.tensor(W[off // 4: off // 4 + n].copy())
        H = H_LP
        self.conv_w = nn.Parameter(g(0x0e0, 180).view(6, 6, 5), requires_grad=False)
        self.conv_b = nn.Parameter(g(0x0c0, 6), requires_grad=False)
        self.in_w = nn.Parameter(g(0x129e0, H * 6).view(H, 6), requires_grad=False)
        self.in_b = nn.Parameter(g(0x12960, H), requires_grad=False)
        self.prelu = nn.Parameter(torch.tensor(W[0x12ce0 // 4]), requires_grad=False)
        self.wi = nn.Parameter(g(0xf8c0, 3 * H * H).view(3 * H, H), requires_grad=False)
        self.wh = nn.Parameter(g(0xc8c0, 3 * H * H).view(3 * H, H), requires_grad=False)
        self.bi = nn.Parameter(g(0xc740, 3 * H), requires_grad=False)
        self.bh = nn.Parameter(g(0xc5c0, 3 * H), requires_grad=False)
        self.up1 = nn.Parameter(torch.stack([g(0x440, H * H * 3), g(0x34c0, H * H * 3)]).view(2, H, H, 3), requires_grad=False)
        self.up1_b = nn.Parameter(torch.stack([g(0x3c0, H), g(0x3440, H)]), requires_grad=False)
        self.up2 = nn.Parameter(torch.stack([g(0x6540, H * H * 3), g(0x95c0, H * H * 3)]).view(2, H, H, 3), requires_grad=False)
        self.up2_b = nn.Parameter(torch.stack([g(0x64c0, H), g(0x9540, H)]), requires_grad=False)
        self.heads_w = nn.Parameter(torch.stack([g(0x40, H), g(0x128e0, H)]), requires_grad=False)
        self.heads_b = nn.Parameter(torch.tensor([W[0x20 // 4], W[0x128c0 // 4]]), requires_grad=False)

    def forward(self, feat, h):
        H = H_LP
        c = F.conv1d(feat.unsqueeze(0), self.conv_w, self.conv_b, stride=4)[0]   # [6, 64]
        x = c.t() @ self.in_w.t() + self.in_b                                     # [64, 32]
        x = torch.where(x < 0, x * self.prelu, x)
        gi = x @ self.wi.t() + self.bi
        gh = h @ self.wh.t() + self.bh
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h_new = (h - n) * z + n
        hT = h_new.t().unsqueeze(0)                                              # [1, 32, 64]
        a = F.conv1d(hT, self.up1[0], self.up1_b[0], padding=1)[0]
        b = F.conv1d(hT, self.up1[1], self.up1_b[1], padding=1)[0]
        u = torch.stack([a, b], -1).reshape(H, 2 * NG)                           # interleave -> [32, 128]
        ue = F.pad(u, (0, 1)).unsqueeze(0)                                       # [1, 32, 129]
        ve = F.conv1d(ue, self.up2[0], self.up2_b[0], padding=1)[0]              # even bins (129)
        vo = F.conv1d(ue, self.up2[1], self.up2_b[1], padding=1)[0]              # odd bins (first 128 used)
        v = torch.stack([ve, vo], -1).reshape(H, 2 * 129)[:, :NB]                # [32, 257]
        heads = torch.sigmoid(self.heads_w @ v + self.heads_b[:, None])          # [2, 257]
        return heads[0], heads[1], h_new


class FastAECStep(nn.Module):
    def __init__(self, W, win, norm):
        super().__init__()
        self.tde = TDENet(W)
        self.lp = LPNet(W)
        n = np.arange(N)[:, None]; k = np.arange(NB)[None]
        ang = 2 * np.pi * n * k / N
        fwd = np.concatenate([np.cos(ang), -np.sin(ang)], 1)                     # x[512] @ fwd -> [re | im]
        c = np.full(NB, 2.0); c[0] = c[-1] = 1.0
        inv = np.concatenate([c[:, None] * np.cos(ang.T), -c[:, None] * np.sin(ang.T)], 0)   # [re|im] @ inv -> x (= irfft*512)
        inv[NB] = 0; inv[2 * NB - 1] = 0                                          # imag of DC / Nyquist ignored
        self.register_buffer('fwd', torch.tensor((fwd * np.asarray(win, np.float64)[:, None]).astype(np.float32)))
        self.register_buffer('inv', torch.tensor((inv * np.asarray(win, np.float64)[None]).astype(np.float32)))
        self.register_buffer('norm', torch.tensor(np.asarray(norm, np.float32)))
        self.register_buffer('bands', torch.tensor(BANDS, dtype=torch.int64))
        onehot = torch.zeros(ND); onehot[-1] = 1
        self.register_buffer('onehot', onehot)

    def forward(self, mic, ref, far_active, tde_on, post, io, ola, flags, tde_stats, tde_maps, tde_vec,
                hist, lp_xw, lp_h, post_xd, post_t, post_s):
        f32 = torch.float32
        started = flags[0] > 0
        tde_init, tde_skip, tde_stable, tde_argmax = flags[1], flags[2], flags[3], flags[4]
        io_new = torch.cat([io[:, HOP:], torch.stack([mic, ref])], 1)
        run = started & (far_active > 0)                     # TDE / LP / post active this frame
        run_tde = run & (tde_on > 0)

        spec = io_new @ self.fwd                             # [2, 514] (mic, ref)
        Y, X = spec[0], spec[1]
        Yr, Yi = _split(Y); Xr, Xi = _split(X)

        # ---------------- TDE features (always advance when TDE runs, also on skip frames)
        mx, my, vx, vy = tde_stats[0], tde_stats[1], tde_stats[2], tde_stats[3]
        b = self.bands
        ax = torch.sqrt(Xr[b] * Xr[b] + Xi[b] * Xi[b] + EPS)
        ay = torch.sqrt(Yr[b] * Yr[b] + Yi[b] * Yi[b] + EPS)
        mx2 = (ax - mx) * BETA + mx; my2 = (ay - my) * BETA + my
        cx = ax - mx2; cy = ay - my2
        vx2 = (cx * cx - vx) * BETA + vx; vy2 = (cy * cy - vy) * BETA + vy
        hcx = torch.cat([tde_maps[0][:, 1:], cx[:, None]], 1)
        histd = torch.cat([tde_maps[1][:, 1:], (1.0 / torch.sqrt(torch.clamp(vx2, min=EPS)))[:, None]], 1)
        C = hcx * (cy * BETA)[:, None] + tde_maps[2] * ALPHA
        isy = 1.0 / torch.sqrt(torch.clamp(vy2, min=EPS))
        feat = torch.clamp(C * isy[:, None] * histd, -1.0, 1.0)

        def level(r, i):
            e = (r * r + i * i).sum() / 257.0
            s = torch.sqrt(torch.clamp(e, min=EPS))
            return torch.clamp((torch.log10(torch.clamp(s, min=EPS)) * 20.0 + 80.0) / 80.0, 0.0, 1.0)
        levels = torch.stack([level(Xr, Xi), level(Yr, Yi)])

        h_t, prev, conf = tde_vec[:16], tde_vec[16:16 + ND], tde_vec[16 + ND]
        s = tde_stable
        lim = torch.where(conf >= 0.9999999,
                          torch.where(s >= 256, 128, torch.where(s >= 96, 4, torch.where(s >= 64, 3, torch.where(s > 15, 2, 1)))),
                          1).to(torch.int32)
        skip_now = (tde_init > 0) & (conf >= 0.999) & (tde_skip < lim)
        probs_net, h_net = self.tde(feat, levels, h_t, prev, tde_init == 0)
        probs = torch.where(skip_now, prev, probs_net)
        h_t2 = torch.where(skip_now, h_t, h_net)
        am = torch.argmax(probs).to(torch.int32)
        conf2 = torch.where(skip_now, conf, probs.max())
        stable2 = torch.where(skip_now, tde_stable,
                              torch.where((tde_stable < 1) | (tde_argmax != am), torch.ones_like(tde_stable),
                                          torch.where(tde_stable != 0x7fffffff, tde_stable + 1, tde_stable)))
        argmax2 = torch.where(skip_now, tde_argmax, am)
        skip2 = torch.where(skip_now, tde_skip + 1, torch.zeros_like(tde_skip))
        init2 = torch.where(skip_now, tde_init, torch.ones_like(tde_init))
        probs_used = torch.where(tde_on > 0, probs, self.onehot)

        # ---------------- delay alignment
        hist2 = torch.cat([hist[1:], X[None]], 0)
        pw = torch.where(probs_used >= 1e-12, probs_used, torch.zeros_like(probs_used))
        Xa = pw @ hist2                                      # [514]
        Ar, Ai = _split(Xa)

        # ---------------- LP
        Xh = torch.cat([lp_xw[0][1:], Xa[None]], 0)          # [4, 514], tap 3 = newest
        Wf = lp_xw[1]
        Xhr, Xhi = _split(Xh); Wr, Wi = _split(Wf)
        yr, yi = _cmul(Wr, Wi, Xhr, Xhi)
        Yh_r, Yh_i = yr.sum(0), yi.sum(0)
        E0r, E0i = Yr - Yh_r, Yi - Yh_i
        P = (Xhr * Xhr + Xhi * Xhi).sum(0)
        x2 = Ar * Ar + Ai * Ai; y2 = Yr * Yr + Yi * Yi
        den = torch.clamp(torch.sqrt(x2 * y2 + 1e-6), min=1e-6)
        lfeat = torch.stack([torch.log(P + 1e-6), torch.log(y2 + 1e-6), torch.log(Yh_r * Yh_r + Yh_i * Yh_i + 1e-6),
                             torch.log(E0r * E0r + E0i * E0i + 1e-6),
                             torch.clamp((Ar * Yr + Ai * Yi) / den, -10.0, 10.0),
                             torch.clamp((Ar * Yi - Ai * Yr) / den, -10.0, 10.0)])
        mu, lam, lp_h2 = self.lp(lfeat, lp_h)
        step = mu / (P + 1e-6)
        ur, ui = _cmul(step * Xhr, -(step * Xhi), E0r, E0i)
        Wr2 = lam * Wr + ur; Wi2 = lam * Wi + ui
        er, ei = _cmul(Wr2, Wi2, Xhr, Xhi)
        Er, Ei = Yr - er.sum(0), Yi - ei.sum(0)

        # ---------------- post-processing (preset 'off' -> bypassed)
        tail_mu, res_on, kappa, floor, decay, dt_pow, coh_th, la, leak0, rel = [post[i] for i in range(10)]
        xd2 = torch.cat([post_xd[1:], Xa[None]], 0)          # [20, 514]; rows 0..15 = frames t-19 .. t-4
        Tx = xd2[:TAIL]
        Txr, Txi = _split(Tx); Tr, Ti = _split(post_t)
        pr, pi = _cmul(Tr, Ti, Txr, Txi)
        pre_r, pre_i = Er - pr.sum(0), Ei - pi.sum(0)
        pwr = P + (Txr * Txr + Txi * Txi).sum(0)
        st = tail_mu * mu / (pwr + 1e-6)
        ur2, ui2 = _cmul(st * Txr, -(st * Txi), pre_r, pre_i)
        Tr2 = lam * Tr + ur2; Ti2 = lam * Ti + ui2
        qr, qi = _cmul(Tr2, Ti2, Txr, Txi)
        e2r, e2i = Er - qr.sum(0), Ei - qi.sum(0)

        Shat, See, Syy, Shh, Syhr, Syhi, Ln, Ld, Gp = [post_s[i] for i in range(9)]
        hr, hi = Yr - e2r, Yi - e2i
        ph = hr * hr + hi * hi; pe = e2r * e2r + e2i * e2i
        Shat2 = torch.maximum(ph, decay * Shat)
        See2 = 0.6 * See + 0.4 * pe
        Syy2 = 0.85 * Syy + 0.15 * y2
        Shh2 = 0.85 * Shh + 0.15 * ph
        Syhr2 = 0.85 * Syhr + 0.15 * (Yr * hr + Yi * hi)
        Syhi2 = 0.85 * Syhi + 0.15 * (Yi * hr - Yr * hi)
        coh = (Syhr2 * Syhr2 + Syhi2 * Syhi2) / (Syy2 * Shh2 + 1e-20)
        learn = (coh > coh_th) & (Shat2 > 1e-9)
        Ln2 = torch.where(learn, la * Ln + (1 - la) * See2 * Shat2, Ln)
        Ld2 = torch.where(learn, la * Ld + (1 - la) * Shat2 * Shat2, Ld)
        leak = torch.where(Ld2 > 0, Ln2 / torch.where(Ld2 > 0, Ld2, torch.ones_like(Ld2)), leak0 * torch.ones_like(Ld2))
        leak = torch.clamp(leak, 1e-4, 1.0)
        kk = kappa * torch.pow(torch.clamp(coh, min=0.0), dt_pow)
        g2 = 1.0 - kk * leak * Shat2 / (See2 + 1e-20)
        G = torch.where(g2 > floor * floor, torch.sqrt(torch.clamp(g2, min=0.0)), floor * torch.ones_like(g2))
        Gpad = torch.cat([G[:1], G, G[-1:]])
        Gsm = 0.5 * G + 0.25 * Gpad[:-2] + 0.25 * Gpad[2:]
        Gs = torch.where(Gsm < Gp, Gsm, Gp + rel * (Gsm - Gp))
        use_res = res_on > 0
        Gs = torch.where(use_res, Gs, torch.ones_like(Gs))
        Or, Oi = e2r * Gs, e2i * Gs
        post_s2 = torch.stack([Shat2, See2, Syy2, Shh2, Syhr2, Syhi2, Ln2, Ld2, torch.where(use_res, Gs, Gp)])

        # ---------------- output spectrum, synthesis
        Espec = torch.where(run, _join(Or, Oi), Y)
        frame_w = Espec @ self.inv                           # windowed time frame [512]
        ola_acc = ola + frame_w
        out = torch.where(started, ola_acc[:HOP] * self.norm, torch.zeros(HOP, dtype=f32))
        ola2 = torch.where(started, torch.cat([ola_acc[HOP:], torch.zeros(HOP, dtype=f32)]), ola)

        # ---------------- gated state updates
        def gate(cond, new, old):
            return torch.where(cond, new, old)
        tde_stats2 = gate(run_tde, torch.stack([mx2, my2, vx2, vy2]), tde_stats)
        tde_maps2 = gate(run_tde, torch.stack([hcx, histd, C]), tde_maps)
        tde_vec2 = gate(run_tde, torch.cat([h_t2, probs, conf2[None]]), tde_vec)
        flags2 = torch.stack([torch.ones_like(flags[0]),
                              gate(run_tde, init2, tde_init), gate(run_tde, skip2, tde_skip),
                              gate(run_tde, stable2, tde_stable), gate(run_tde, argmax2, tde_argmax)])
        hist_o = gate(run, hist2, hist)
        lp_xw2 = gate(run, torch.stack([Xh, _join(Wr2, Wi2)]), lp_xw)
        lp_h_o = gate(run, lp_h2, lp_h)
        post_xd2 = gate(run, xd2, post_xd)
        post_t2 = gate(run, _join(Tr2, Ti2), post_t)
        post_s_o = gate(run, post_s2, post_s)
        delay = torch.where(run, torch.where(tde_on > 0, (ND - 1) - argmax2, torch.zeros_like(argmax2)), -torch.ones_like(argmax2))
        return (out, probs_used, delay.reshape(1), io_new, ola2, flags2, tde_stats2, tde_maps2, tde_vec2,
                hist_o, lp_xw2, lp_h_o, post_xd2, post_t2, post_s_o)


OUTPUT_NAMES = ['out', 'probs', 'delay_frames'] + [k + '_out' for k in STATE_NAMES]
INPUT_NAMES = ['mic', 'ref', 'far_active', 'tde_on', 'post'] + STATE_NAMES


DEFAULT_PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'fastaec_16k_params.npy')


def analysis_window():
    """Periodic sqrt-Hann window and per-sample WOLA output gain."""
    win = np.sqrt((1.0 - np.cos(np.arange(N, dtype=np.float32) * np.float32(6.2831855) / np.float32(N))) * 0.5)
    win = win.astype(np.float32)
    norm = np.zeros(HOP, np.float32)
    for i in range(HOP):
        s = np.float32(0)
        for k in range(i, N, HOP):
            s += win[k] * win[k]
        norm[i] = 1.0 / (N * s) if s > 0 else 0.0
    return win, norm


def load_assets(path=DEFAULT_PARAMS):
    """Flat float32 parameter buffer W (indexed by byte offset // 4), window and WOLA gain."""
    W = np.load(path).astype(np.float32)
    win, norm = analysis_window()
    return W, win, norm


class Host:
    """Reference host loop (int16 framing, far-end hang-over, state plumbing) around any step fn."""

    def __init__(self, step_fn, post='off', tde=True):
        self.step_fn, self.post, self.tde = step_fn, post_params(post), tde
        self.reset()

    def reset(self):
        self.state = {k: v.numpy() for k, v in initial_state().items()}
        self.far_active, self.silent = 0, 0

    def process_frame(self, mic16, ref16):
        if np.any(ref16 != 0):
            self.far_active, self.silent = 1, 0
        elif self.far_active:
            if self.silent < 300:
                self.silent += 1
            else:
                self.far_active = 0
        sc = np.float32(1 / 32768)
        feeds = dict(mic=mic16.astype(np.float32) * sc, ref=ref16.astype(np.float32) * sc,
                     far_active=np.array(self.far_active, np.int32), tde_on=np.array(int(self.tde), np.int32),
                     post=self.post, **self.state)
        res = self.step_fn(feeds)
        for k in STATE_NAMES:
            self.state[k] = res[k + '_out']
        y = np.nan_to_num(res['out'].astype(np.float32) * np.float32(32768.0))
        return np.clip(np.rint(y), -32768, 32767).astype(np.int16), int(res['delay_frames'][0])

    def process(self, mic, ref):
        n = len(mic); pad = (-n) % HOP
        mic = np.pad(mic, (0, pad)); ref = np.pad(ref, (0, pad))
        out = np.empty(len(mic), np.int16); delays = []
        for o in range(0, len(mic), HOP):
            out[o:o + HOP], d = self.process_frame(mic[o:o + HOP], ref[o:o + HOP])
            delays.append(d)
        return out[:n], np.array(delays)


def torch_step_fn(model):
    def fn(feeds):
        with torch.no_grad():
            args = [torch.from_numpy(np.asarray(feeds[k])) for k in INPUT_NAMES]
            outs = model(*args)
        return {k: v.numpy() for k, v in zip(OUTPUT_NAMES, outs)}
    return fn
