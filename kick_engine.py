"""TMFU Kick Remover - prototype engine.

Removes only the kick drum from a full mix:
 1. finds every kick hit (low-band onset detection)
 2. learns the track's own kick waveform (aligned robust average of all hits)
 3. per hit: aligns the learned kick with sub-sample precision and fits a smooth
    gain curve (tracks velocity + mastering-limiter pumping), then subtracts it
    phase-coherently -> everything else stays untouched
 4. optional spectral clean-up of the small leftovers (soft Wiener mask)

Optionally (--snare) removes the snare too, with the same learn-and-subtract
approach plus a longer spectral clean-up for the snare's noisy wires.

Usage: python kick_engine.py input.wav [--out-dir DIR] [--cleanup 0..1] [--snare]
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, find_peaks, stft, istft


# ----------------------------------------------------------------------------- io
def load_audio(path):
    """Any format -> float64 (n, ch), sr. Uses ffmpeg for non-wav or exotic wavs."""
    try:
        sr, x = wavfile.read(path)
    except Exception:
        tmp = tempfile.mktemp(suffix='.wav')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', path, '-c:a', 'pcm_f32le', tmp], check=True)
        sr, x = wavfile.read(tmp)
        os.remove(tmp)
    if x.dtype.kind == 'i':
        x = x / float(2 ** (8 * x.dtype.itemsize - 1))
    elif x.dtype.kind == 'u':
        x = (x - 128) / 128.0
    x = x.astype(np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return x, sr


def save_wav(path, x, sr, bits=24):
    """24-bit PCM via ffmpeg (keeps master quality); float32 fallback."""
    tmp = tempfile.mktemp(suffix='.wav')
    wavfile.write(tmp, sr, x.astype(np.float32))
    codec = {16: 'pcm_s16le', 24: 'pcm_s24le', 32: 'pcm_f32le'}[bits]
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-c:a', codec, path], check=True)
    os.remove(tmp)


# ------------------------------------------------------------------ helpers
def frac_shift(seg, shift):
    """Delay signal by `shift` samples (can be fractional) via FFT phase ramp."""
    n = len(seg)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    S = np.fft.rfft(seg, nfft, axis=0)
    w = np.exp(-2j * np.pi * np.fft.rfftfreq(nfft) * shift)
    if S.ndim == 2:
        w = w[:, None]
    return np.fft.irfft(S * w, nfft, axis=0)[:n]


def best_lag(a, b, maxlag):
    """Lag (fractional) that best aligns b to a: a[t] ~ b[t - lag]."""
    n = len(a)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    c = np.concatenate([c[-maxlag:], c[:maxlag + 1]])
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:  # parabolic interpolation for sub-sample precision
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        d = 0.0
    return i - maxlag + d


# ------------------------------------------------------------ 1. kick detection
def detect_kicks(x, sr, sens=1.0):
    mono = x.mean(1)
    low = sosfiltfilt(butter(4, [30, 160], 'band', fs=sr, output='sos'), mono)
    hop = int(sr * 0.002)
    env = np.sqrt(np.convolve(low ** 2, np.ones(hop * 3) / (hop * 3), 'same'))[::hop]
    le = np.log(env + 1e-5)
    flux = np.maximum(np.diff(le, prepend=le[0]), 0)
    flux = np.convolve(flux, np.ones(5), 'same')
    win = int(1.0 / 0.002)
    from scipy.ndimage import median_filter
    med = median_filter(flux, win)
    thr = med + (1.5 / sens) * np.std(flux)
    loud = env > np.percentile(env, 40)
    pk, _ = find_peaks(flux * loud, height=thr, distance=int(0.09 / 0.002))
    # onset = rising edge before the flux peak
    on = []
    for p in pk:
        q = p
        while q > 0 and flux[q - 1] > 0.15 * flux[p] and p - q < 15:
            q -= 1
        on.append(q * hop)
    on = np.array(on, dtype=int)
    return on


def pick_kick_cluster(x, sr, cand, L, pre, min_sim=0.75, lp=None):
    """Among onset candidates keep the biggest group of mutually similar hits
    (the kick), rejecting bass notes, toms, etc."""
    lp = butter(4, 2000, 'low', fs=sr, output='sos') if lp is None else lp
    n = int(min(L, 0.12 * sr))
    mono = sosfiltfilt(lp, x.mean(1))
    F = []
    ok = []
    for o in cand:
        s = o - pre
        if s < 0 or s + n > len(mono):
            continue
        v = mono[s:s + n].copy()
        v /= np.linalg.norm(v) + 1e-12
        F.append(v)
        ok.append(o)
    F = np.array(F)
    ok = np.array(ok)
    H = len(F)
    maxlag = int(0.004 * sr)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    S = np.fft.rfft(F, nfft, axis=1)
    sub = np.arange(H) if H <= 300 else np.random.default_rng(0).choice(H, 300, replace=False)
    sim = np.zeros((H, len(sub)))
    for j, k in enumerate(sub):
        c = np.fft.irfft(S * np.conj(S[k])[None], nfft, axis=1)
        c = np.concatenate([c[:, -maxlag:], c[:, :maxlag + 1]], 1)
        sim[:, j] = c.max(1)
    score = np.median(sim, 1)
    medoid = int(np.argmax(score))
    # similarity of every candidate to the medoid
    c = np.fft.irfft(S * np.conj(S[medoid])[None], nfft, axis=1)
    c = np.concatenate([c[:, -maxlag:], c[:, :maxlag + 1]], 1).max(1)
    return ok[c >= min_sim], c


def matched_filter_onsets(x, sr, tpl, pre, thr=0.7, min_gap=0.09, lp=None):
    """Find every kick by sliding the learned kick over the track (normalized
    cross-correlation in the band where the kick lives)."""
    lp = butter(4, 2000, 'low', fs=sr, output='sos') if lp is None else lp
    n = int(min(len(tpl), 0.12 * sr))
    m = sosfiltfilt(lp, x.mean(1))
    t = sosfiltfilt(lp, tpl.mean(1))[:n]
    t = t - t.mean()
    t /= np.linalg.norm(t) + 1e-12
    from scipy.signal import fftconvolve
    num = fftconvolve(m, t[::-1], 'full')[n - 1:]  # num[s] = sum m[s+k] t[k]
    e = np.sqrt(np.maximum(fftconvolve(m ** 2, np.ones(n), 'full')[n - 1:], 1e-12))
    ncc = num / e
    # level check: reject near-silent matches
    gain = num  # projection = estimated kick amplitude
    pk, _ = find_peaks(ncc, height=thr, distance=int(min_gap * sr))
    g = gain[pk]
    keep = g > 0.15 * np.median(g) if len(g) else []
    return pk[keep] + pre, ncc


# --------------------------------------------------------- 2. learn the kick
def learn_template(x, sr, onsets, L, pre, lp=None, lowb=None, attack_ms=120.0):
    n, ch = x.shape
    segs = []
    for o in onsets:
        s = o - pre
        if s < 0 or s + L > n:
            continue
        segs.append(x[s:s + L].copy())
    segs = np.array(segs)  # (H, L, ch)
    tpl = np.median(segs, 0)
    maxlag = int(0.004 * sr)
    lp = butter(4, 2000, 'low', fs=sr, output='sos') if lp is None else lp
    lowb = butter(4, 300, 'low', fs=sr, output='sos') if lowb is None else lowb
    H = len(segs)
    keep = np.ones(H, bool)
    for it in range(6):
        ref = sosfiltfilt(lp, tpl.mean(1))
        al = []
        for sgm in segs:
            lag = best_lag(sosfiltfilt(lp, sgm.mean(1)), ref, maxlag)
            al.append(frac_shift(sgm, -lag))
        al = np.array(al)
        # per-hit gain
        tf = tpl.reshape(-1)
        g = np.array([a.reshape(-1) @ tf / max(tf @ tf, 1e-12) for a in al])
        g = np.maximum(g, 1e-3)
        # pollution score that does NOT trust the template: clean hits look alike,
        # hits with bass/other sounds on top differ from most others.
        # (compare the first 150 ms in the low band, where the kick lives)
        nlow = al.shape[1]
        F = sosfiltfilt(lowb, al[:, :nlow].mean(2), axis=1) / g[:, None]
        if H > 400:
            idx = np.random.default_rng(0).choice(H, 400, replace=False)
        else:
            idx = np.arange(H)
        D = np.array([[np.sum((F[i] - F[j]) ** 2) for j in idx] for i in range(H)])
        err = np.median(D, 1)
        frac = 0.6 if it == 0 else 0.25
        nk = max(3, int(np.ceil(frac * H)))
        keep = np.argsort(err)[:nk]
        sel = al[keep] / g[keep][:, None, None]
        if len(sel) >= 5:
            lo, hi = np.percentile(sel, [20, 80], axis=0)
            mask = (sel >= lo) & (sel <= hi)
            tpl = (sel * mask).sum(0) / np.maximum(mask.sum(0), 1)
        else:
            tpl = np.median(sel, 0)
        tpl *= np.median(g)
    tpl = enforce_decay(tpl, sr, nper=2048, attack_ms=attack_ms)
    # fade-in/out the template edges
    f_in, f_out = int(0.0005 * sr), int(0.03 * sr)
    tpl[:f_in] *= np.linspace(0, 1, f_in)[:, None]
    tpl[-f_out:] *= np.linspace(1, 0, f_out)[:, None]
    return tpl


def align_hits(x, sr, onsets, pre, ref, al_sos, win, maxlag):
    """Fractional lag of every hit vs `ref` (already filtered, length `win`),
    measured in the band `al_sos` over the first `win` samples of the hit."""
    lags = []
    for o in onsets:
        s0 = max(0, o - pre - maxlag)
        seg = sosfiltfilt(al_sos, x[s0:o - pre + win + maxlag].mean(1))
        r = np.zeros(len(seg))
        off = (o - pre) - s0
        r[off:off + win] = ref[:max(0, min(win, len(seg) - off))]
        lags.append(best_lag(seg, r, maxlag) if len(seg) > 2 * maxlag + 30 else 0.0)
    return np.array(lags)


def learn_template_robust(x, sr, onsets, L, pre, al_sos, lags):
    """Template for sounds that don't dominate their band (snare): undo each
    hit's lag, normalise its level (measured in `al_sos`, where the hit
    dominates) and take a trimmed mean. What isn't locked to the hits averages
    away."""
    n = len(x)
    segs = []
    for o, lg in zip(onsets, lags):
        if o - pre >= 0 and o - pre + L <= n:
            segs.append(frac_shift(x[o - pre:o - pre + L], -lg))
    segs = np.array(segs)
    w = int(0.08 * sr)
    hf = sosfiltfilt(al_sos, segs[:, :w].mean(2), axis=1)
    ref = np.median(hf, 0)
    g = hf @ ref / max(ref @ ref, 1e-12)
    g = np.clip(g, 0.25 * np.median(g), 4 * np.median(g))
    sel = segs / g[:, None, None]
    if len(sel) >= 5:
        lo, hi = np.percentile(sel, [20, 80], axis=0)
        m = (sel >= lo) & (sel <= hi)
        tpl = (sel * m).sum(0) / np.maximum(m.sum(0), 1)
    else:
        tpl = np.median(sel, 0)
    tpl *= np.median(g)
    f_in, f_out = int(0.0005 * sr), int(0.03 * sr)
    tpl[:f_in] *= np.linspace(0, 1, f_in)[:, None]
    tpl[-f_out:] *= np.linspace(1, 0, f_out)[:, None]
    return tpl


def enforce_decay(tpl, sr, nper=2048, hop=None, attack_ms=120.0):
    """Per frequency bin, after that bin's own peak (searched in the first
    `attack_ms`), the magnitude may only decay. Removes notes that start later."""
    hop=hop or nper//32
    L,ch=tpl.shape; pad=nper
    z=np.pad(tpl,((pad,pad),(0,0)))
    _,_,Z=stft(z.T,sr,nperseg=nper,noverlap=nper-hop,boundary=None,padded=True)
    mag=np.abs(Z); ph=Z/np.maximum(mag,1e-15)
    t0=max(0,(pad-nper//2)//hop); ta=t0+int((attack_ms/1000*sr+nper/2)/hop)
    pk=t0+np.argmax(mag[...,t0:ta],-1)  # (ch,F)
    T=mag.shape[-1]; tt=np.arange(T)
    after=tt[None,None,:]>=pk[...,None]
    m2=np.where(after,mag,np.inf)
    cm=np.minimum.accumulate(m2,axis=-1)
    out=np.where(after,cm,mag)
    _,y=istft(out*ph,sr,nperseg=nper,noverlap=nper-hop,boundary=False)
    y=y.T[pad:pad+L]
    if len(y)<L: y=np.pad(y,((0,L-len(y)),(0,0)))
    return y


# ---------------------------------------------- 3. coherent per-hit subtraction
def subtract_kicks(x, sr, onsets, tpl, pre, knots=6, ridge=0.3, lp=None, lags=None):
    n, ch = x.shape
    L = len(tpl)
    kick = np.zeros_like(x)
    resid = x.copy()
    maxlag = int(0.004 * sr)
    lp = butter(4, 2000, 'low', fs=sr, output='sos') if lp is None else lp
    ref = sosfiltfilt(lp, tpl.mean(1))
    # smooth gain basis: overlapping raised-cosine bumps (log-spaced, dense early)
    t = np.arange(L)
    centers = np.concatenate([[0], np.geomspace(0.01 * sr, L - 1, knots - 1)])
    B = []
    for i, c in enumerate(centers):
        left = centers[i - 1] if i > 0 else -1
        right = centers[i + 1] if i < len(centers) - 1 else L + 1
        b = np.zeros(L)
        m1 = (t >= left) & (t <= c)
        m2 = (t > c) & (t <= right)
        b[m1] = 0.5 - 0.5 * np.cos(np.pi * (t[m1] - left) / max(c - left, 1))
        b[m2] = 0.5 + 0.5 * np.cos(np.pi * (t[m2] - c) / max(right - c, 1))
        B.append(b)
    B = np.array(B)  # (K, L)
    B /= B.sum(0, keepdims=True) + 1e-12
    info = []
    for k, o in enumerate(onsets):
        s = o - pre
        if s < 0:
            continue
        e = min(n, s + L)
        seg = resid[s:e]
        ll = e - s
        lag = lags[k] if lags is not None else best_lag(sosfiltfilt(lp, seg.mean(1), padlen=min(ll - 1, 27)) if ll > 30 else seg.mean(1), ref[:ll], maxlag)
        tp = frac_shift(tpl, lag)[:ll]
        est = np.zeros((ll, ch))
        for c in range(ch):
            A = (B[:, :ll] * tp[:, c]).T  # (ll, K)
            # weight early (body) samples more: that's where kick dominates
            g0 = (A.sum(1) @ seg[:, c]) / max(A.sum(1) @ A.sum(1), 1e-12)
            AtA = A.T @ A
            reg = ridge * np.trace(AtA) / len(AtA)
            coef = np.linalg.solve(AtA + reg * np.eye(len(AtA)), A.T @ seg[:, c] + reg * g0)
            coef = np.clip(coef, 0, 2.0 * max(g0, 1e-3))
            est[:, c] = A @ coef
        kick[s:e] += est
        resid[s:e] -= est
        info.append((o, lag))
    return resid, kick, info


# ----------------------------------------------------- 4. spectral clean-up
def spectral_cleanup(x, kick, sr, amount=0.5, bass_protect=0.5):
    """Soft Wiener mask that removes leftover kick energy where the kick estimate
    is strong relative to the residual. amount=0 disables it."""
    if amount <= 0:
        return x - kick, kick
    nper = 4096
    hop = nper // 4
    f, _, X = stft(x.T, sr, nperseg=nper, noverlap=nper - hop)
    _, _, K = stft(kick.T, sr, nperseg=nper, noverlap=nper - hop)
    R = X - K
    # leftover kick power ~ fraction of kick power (template mismatch)
    beta = amount * 0.15
    w = np.ones_like(f)
    w[f < 200] = 1 - bass_protect * 0.6  # protect bass region a little
    Pk = (beta * np.abs(K) ** 2) * w[None, :, None]
    Pr = np.abs(R) ** 2
    M = Pr / (Pr + Pk + 1e-12)
    from scipy.ndimage import uniform_filter
    M = uniform_filter(M, size=(1, 3, 3))
    Rc = R * M
    _, r = istft(Rc, sr, nperseg=nper, noverlap=nper - hop)
    r = r.T[:len(x)]
    if len(r) < len(x):
        r = np.pad(r, ((0, len(x) - len(r)), (0, 0)))
    return r, x - r


# ------------------------------------------- 4b. attack / click clean-up
def attack_cleanup(r, sr, onsets, amount=1.0, win_ms=(-4, 30), floor=0.05, nper=256, full_ms=12):
    """The kick's click changes from hit to hit, so it can't be subtracted
    phase-coherently. Around each hit, every time-frequency bin that rose above
    what was there just before the hit is pulled back toward that background
    level (amount=1 -> fully back to background). Only the attack window of
    each kick is touched; everything between kicks is left bit-identical."""
    if amount <= 0 or len(onsets) < 1:
        return r
    hop = nper // 8
    f, tt, Z = stft(r.T, sr, nperseg=nper, noverlap=nper - hop)  # (ch,F,T)
    p = np.abs(Z) ** 2
    T = p.shape[-1]
    fr = lambda s: int(round(s / hop))
    a0, a1 = fr(win_ms[0] / 1000 * sr), fr(win_ms[1] / 1000 * sr)
    b0, b1 = fr(-0.05 * sr), fr(-0.012 * sr)
    W = a1 - a0
    # amount ramps: full in the first 12 ms, fading out by the window end
    tw = (np.arange(W) + a0) * hop / sr * 1000
    ramp = np.clip((win_ms[1] - tw) / (win_ms[1] - full_ms), 0, 1)
    ramp = np.minimum(ramp, np.clip((tw - win_ms[0]) / 2.0, 0, 1))
    G = np.ones_like(p)
    for o in onsets:
        c = fr(o)
        if c + b0 < 0 or c + a1 >= T:
            continue
        bg = np.median(p[..., c + b0:c + b1], -1, keepdims=True)
        seg = np.maximum(p[..., c + a0:c + a1], 1e-20)
        target = bg + (1 - amount * ramp) * np.maximum(seg - bg, 0)
        g = np.sqrt(np.clip(target / seg, floor ** 2, 1))
        G[..., c + a0:c + a1] = np.minimum(G[..., c + a0:c + a1], g)
    from scipy.ndimage import uniform_filter
    G = uniform_filter(G, size=(1, 3, 3))
    Y = Z * G
    _, y = istft(Y, sr, nperseg=nper, noverlap=nper - hop)
    y = y.T[:len(r)]
    if len(y) < len(r):
        y = np.pad(y, ((0, len(r) - len(y)), (0, 0)))
    # bit-exact outside the touched regions
    out = r.copy()
    m = np.zeros(len(r), bool)
    for o in onsets:
        m[max(0, o + int((win_ms[0] - 8) / 1000 * sr)):o + int((win_ms[1] + 8) / 1000 * sr)] = True
    out[m] = y[m]
    return out


# ------------------------------------------------------------------ snare
def detect_snares(x, sr, sens=1.0):
    """Snare candidates: moments where the energy jumps at the same time in the
    body band (150-1200 Hz) AND in the wire/noise band (2-9 kHz), comparing the
    next 60 ms with the previous 30 ms. Hi-hats have no body, bass notes and
    pads have no noise, so requiring both keeps mostly snares/claps."""
    mono = x.mean(1)
    hop = int(sr * 0.001)
    a, b = int(0.06 * sr), int(0.03 * sr)
    J = []
    for band in ([150, 1200], [2000, min(9000, 0.45 * sr)]):
        y = sosfiltfilt(butter(4, band, 'band', fs=sr, output='sos'), mono) ** 2
        c = np.concatenate([[0], np.cumsum(y)])
        t = np.arange(b, len(mono) - a, hop)
        J.append(np.sqrt(((c[t + a] - c[t]) / a) / ((c[t] - c[t - b]) / b + 1e-12)))
    jb, jh = J
    score = np.sqrt(jb * jh) * ((jb > 1.1) & (jh > 1.1))
    pk, _ = find_peaks(score, height=1 + 0.5 / sens, distance=int(0.09 * sr / hop))
    return b + pk * hop


def process_snare(x, sr, sens=1.0, amount=1.0, verbose=True):
    """Same idea as the kick: learn the track's snare, subtract its tonal body
    phase-coherently (< 1.2 kHz), then pull the noisy wires/attack of every hit
    back to the background level."""
    cand = detect_snares(x, sr, sens * 2)  # generous: the gates below decide
    if len(cand) < 3:
        raise RuntimeError('Troppo pochi snare trovati')
    pre = int(0.008 * sr)
    L0 = int(0.12 * sr)
    bp = butter(4, [150, min(6000, 0.45 * sr)], 'band', fs=sr, output='sos')
    body = butter(4, [150, 1200], 'band', fs=sr, output='sos')
    mono = x.mean(1)
    xl = sosfiltfilt(body, mono)
    xh = sosfiltfilt(butter(4, [2000, min(9000, 0.45 * sr)], 'band', fs=sr, output='sos'), mono)
    w60, w30 = int(0.06 * sr), int(0.03 * sr)

    def jumps(o):
        # energy after the hit vs just before, in the body and in the wires
        if o <= w30 or o + w60 > len(mono):
            return 1.0, 1.0
        return tuple(np.sqrt(np.mean(y[o:o + w60] ** 2) / (np.mean(y[o - w30:o] ** 2) + 1e-12))
                     for y in (xl, xh))

    J = np.array([jumps(o) for o in cand])
    score = np.sqrt(J[:, 0] * J[:, 1]) * (np.min(J, 1) > 1.1)
    # seeds: clear snare hits only. If there are none, there is no snare to
    # remove (better to say so than to carve holes in hats/kick leftovers)
    seeds = cand[score >= 3.5]
    if len(seeds) < 4:
        seeds = cand[score >= 1 + 1.5 / sens]
    if len(seeds) < 4:
        raise RuntimeError('Nessuno snare riconoscibile nel brano')
    first, _ = pick_kick_cluster(x, sr, np.sort(seeds), L0, pre, min_sim=0.6, lp=bp)
    if len(first) < 4:
        first = np.sort(seeds)
    # a real snare jumps in BOTH bands about as much as the seed snares
    jref = np.log(np.maximum(np.median([jumps(o) for o in first], 0), 1.05))
    lj = np.log(np.maximum(J, 1e-3))
    ok = np.all(lj >= 0.35 * jref / sens, 1)
    # ...and looks like them (similarity to the most typical seed)
    sel, sim = pick_kick_cluster(x, sr, np.sort(np.concatenate([first, cand[ok]])), L0, pre,
                                 min_sim=0.3 / sens, lp=bp)
    onsets = np.array(sorted(set(sel.tolist()) & set(cand[ok].tolist()) | set(first.tolist())))
    # drop doubles (same hit found twice)
    keep = np.concatenate([[True], np.diff(onsets) > 0.06 * sr])
    onsets = onsets[keep]
    if len(onsets) < 3:
        raise RuntimeError('Troppo pochi snare trovati')
    gaps = np.diff(onsets)
    L = int(min(0.3 * sr, max(0.12 * sr, 0.98 * np.percentile(gaps, 10))))
    # align the hits on their attack in 1-8 kHz, where the snare dominates
    # (the body band is often covered by bass, pads, vocals)
    hb = butter(4, [1000, min(8000, 0.45 * sr)], 'band', fs=sr, output='sos')
    w = int(0.08 * sr)
    ref_hit = onsets[int(np.argmax([np.prod(jumps(o)) for o in onsets]))]
    ref = sosfiltfilt(hb, x[ref_hit - pre:ref_hit - pre + w].mean(1))
    lags = align_hits(x, sr, onsets, pre, ref, hb, w, int(0.03 * sr))
    onsets = onsets + np.round(lags).astype(int)
    lags = np.zeros(len(onsets))
    for _ in range(2):
        tpl = learn_template_robust(x, sr, onsets, L, pre, hb, lags)
        ref = sosfiltfilt(hb, tpl[:w].mean(1))
        lags = align_hits(x, sr, onsets, pre, ref, hb, w, int(0.002 * sr))
    tpl = learn_template_robust(x, sr, onsets, L, pre, hb, lags)
    # phase-coherent subtraction only of the tonal body (< 1.2 kHz); the
    # wires/noise above vary from hit to hit and are handled by attack_cleanup
    tpl = sosfiltfilt(butter(4, 1200, 'low', fs=sr, output='sos'), tpl, axis=0)
    resid, sn, _ = subtract_kicks(x, sr, onsets, tpl, pre, lp=bp, lags=lags)
    rest = attack_cleanup(resid, sr, onsets, amount=amount, win_ms=(-4, 180), nper=512, full_ms=50)
    if verbose:
        print(f'snare trovati: {len(onsets)}')
    return rest, x - rest, onsets


# ---------------------------------------------------------------- pipeline
def process(x, sr, sens=1.0, cleanup=0.0, bass_protect=0.5, click=1.0, verbose=True):
    cand = detect_kicks(x, sr, sens)
    if len(cand) < 3:
        raise RuntimeError('Troppo pochi kick trovati')
    pre = int(0.008 * sr)
    L0 = int(0.12 * sr)
    # seeds: hits whose low band jumps clearly out of what was there before
    low = sosfiltfilt(butter(4, [30, 150], 'band', fs=sr, output='sos'), x.mean(1))
    w40, w30 = int(0.06 * sr), int(0.03 * sr)
    jumps = np.array([np.sqrt(np.mean(low[o:o + w40] ** 2)) /
                      (np.sqrt(np.mean(low[max(0, o - w30):o] ** 2)) + 1e-6) if o > w30 else 0 for o in cand])
    seeds = cand[jumps >= 6]
    if len(seeds) < 4:
        seeds = cand[np.argsort(-jumps)[:max(4, len(cand) // 4)]]
    first, _ = pick_kick_cluster(x, sr, np.sort(seeds), L0, pre, min_sim=0.6)
    if len(first) < 4:
        first = np.sort(seeds)
    ioi = np.median(np.diff(first))
    L = int(min(0.6 * sr, max(0.25 * sr, 0.98 * ioi + 0.01 * sr)))
    tpl = learn_template(x, sr, first, L, pre)
    # refine positions with the matched filter (finds missed kicks, drops bass notes)
    onsets, ncc = matched_filter_onsets(x, sr, tpl, pre, thr=0.6 / sens)
    # level gate: a real kick has a level comparable to the seed kicks
    lvl = lambda o: np.sqrt(np.mean(low[o:o + w40] ** 2))
    ref = np.median([lvl(o) for o in first])
    onsets = np.array([o for o in onsets if lvl(o) >= 0.35 * ref / sens], dtype=int)
    # re-anchor: move onsets so the template starts right at the kick attack
    env = np.convolve(np.abs(tpl.mean(1)), np.ones(int(0.001 * sr)) / int(0.001 * sr), 'same')
    start = int(np.argmax(env > 0.05 * env.max()))
    onsets = onsets + (start - pre)
    ioi = np.median(np.diff(onsets))
    L = int(min(0.6 * sr, 0.98 * ioi + 0.01 * sr))
    tpl = learn_template(x, sr, onsets, L, pre)
    resid, kick, info = subtract_kicks(x, sr, onsets, tpl, pre)
    # second pass: re-learn template on (x - other kicks) for cleaner estimate
    tpl2 = learn_template(resid + kick, sr, onsets, L, pre)
    # phase-coherent subtraction only where the kick is stable (< ~1.5 kHz);
    # the click above is handled by attack_cleanup
    tpl2 = sosfiltfilt(butter(4, 1500, 'low', fs=sr, output='sos'), tpl2, axis=0)
    resid, kick, info = subtract_kicks(x, sr, onsets, tpl2, pre)
    rest, kick_out = spectral_cleanup(x, kick, sr, cleanup, bass_protect)
    rest = attack_cleanup(rest, sr, onsets, amount=click)
    kick_out = x - rest
    if verbose:
        print(f'kick trovati: {len(onsets)}  (intervallo medio {ioi / sr * 1000:.0f} ms, '
              f'~{60 * sr / ioi:.1f} BPM se in 4/4), lunghezza impronta {L / sr * 1000:.0f} ms')
    return rest, kick_out, onsets, tpl2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('--out-dir', default='.')
    ap.add_argument('--sens', type=float, default=1.0)
    ap.add_argument('--cleanup', type=float, default=0.0)
    ap.add_argument('--bass-protect', type=float, default=0.5)
    ap.add_argument('--click', type=float, default=1.0)
    ap.add_argument('--snare', action='store_true', help='rimuovi anche lo snare')
    a = ap.parse_args()
    x, sr = load_audio(a.input)
    rest, kick, _, _ = process(x, sr, a.sens, a.cleanup, a.bass_protect, a.click)
    base = os.path.splitext(os.path.basename(a.input))[0]
    if a.snare:
        rest, snare, _ = process_snare(rest, sr, a.sens)
        save_wav(os.path.join(a.out_dir, f'{base} - senza kick e snare.wav'), rest, sr)
        save_wav(os.path.join(a.out_dir, f'{base} - solo snare.wav'), snare, sr)
    else:
        save_wav(os.path.join(a.out_dir, f'{base} - senza kick.wav'), rest, sr)
    save_wav(os.path.join(a.out_dir, f'{base} - solo kick.wav'), kick, sr)


if __name__ == '__main__':
    main()
