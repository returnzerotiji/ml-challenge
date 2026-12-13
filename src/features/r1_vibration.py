"""Round 1 (Factory Doctor) physics-guided vibration features.

FS = 2048 Hz, N = 2048 -> rfft bin k is exactly k Hz.

Families (each a hypothesis from the problem statement):
  time      : rms, peak, crest, kurtosis, skew, percentile asymmetry, clipping   (looseness = lopsided/clipped;
              bearing = impulsive -> high kurtosis/crest)
  order     : spectrum amplitude at 0.5X..10X of the machine's own speed, ratios to 1X
              (imbalance = 1X; misalignment = 2X/3X; looseness = many harmonics + half orders)
  hum       : 50/100 Hz line amplitude + whether 1X/2X coincide with them (look-alike guard)
  bands     : log energy in fixed bands incl. the 400-1000 Hz ringing band
  envelope  : envelope spectrum of the 400-1000 Hz band at BPFO/BPFI/2*BSF (+ harmonics, BPFI +-1X
              sidebands) of the fitted bearing, normalised by the envelope noise floor (bearing_fault)
  meta      : machine_type, rpm, load, power, bearing_model, sensor_mount, age, temperature

Usage:
    python -m src.features.r1_vibration      # writes data/processed/r1_{train,test}_v1.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.core import ROOT

FS = 2048
N = 2048
RAW = ROOT / "data/raw/round1"
OUT = ROOT / "data/processed"
ORDERS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10]
EPS = 1e-9


def _peak_at(A: np.ndarray, freqs: np.ndarray, rel_tol: float = 0.007, abs_tol: float = 1.0) -> np.ndarray:
    """Max amplitude of spectrum rows A[i] within +-tol of freqs[i] (Hz == bin index)."""
    n, m = A.shape
    tol = np.maximum(abs_tol, rel_tol * freqs)
    lo = np.clip(np.floor(freqs - tol).astype(int), 1, m - 1)
    hi = np.clip(np.ceil(freqs + tol).astype(int), 1, m - 1)
    width = int((hi - lo).max()) + 1
    idx = np.clip(lo[:, None] + np.arange(width)[None, :], 0, m - 1)
    vals = np.take_along_axis(A, idx, axis=1)
    vals[idx > hi[:, None]] = 0.0
    valid = freqs < m - 1
    return np.where(valid, vals.max(axis=1), np.nan)


def features_chunk(X: np.ndarray, meta: pd.DataFrame, bearings: pd.DataFrame) -> pd.DataFrame:
    X = X.astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    f0 = meta["rpm"].to_numpy(dtype=float) / 60.0
    out: dict[str, np.ndarray] = {}

    # ---------------- time domain
    rms = X.std(axis=1) + EPS
    p01, p99 = np.percentile(X, 1, axis=1), np.percentile(X, 99, axis=1)
    mx, mn = X.max(axis=1), X.min(axis=1)
    out["rms"] = rms
    out["log_rms"] = np.log(rms)
    out["peak"] = np.abs(X).max(axis=1)
    out["crest"] = out["peak"] / rms
    out["kurtosis"] = stats.kurtosis(X, axis=1)
    out["skew"] = stats.skew(X, axis=1)
    out["p99_p01_asym"] = (p99 + p01) / rms          # lopsided waveform
    out["max_min_asym"] = (mx + mn) / rms
    out["clip_frac_hi"] = (X >= mx[:, None] - 0.01 * (mx - mn)[:, None]).mean(axis=1)  # flat-topped
    out["clip_frac_lo"] = (X <= mn[:, None] + 0.01 * (mx - mn)[:, None]).mean(axis=1)

    # ---------------- spectrum (Hann window to limit leakage between orders)
    w = np.hanning(N)
    A = np.abs(np.fft.rfft(X * w, axis=1)) * 2 / w.sum()          # amplitude in g per bin
    P = A ** 2
    for a, b in [(1, 20), (20, 50), (50, 120), (120, 250), (250, 400), (400, 1000), (1000, 1024)]:
        out[f"band_{a}_{b}"] = np.log(P[:, a:b].sum(axis=1) + EPS)
    out["band_ring_rel"] = out["band_400_1000"] - np.log(P[:, 1:].sum(axis=1) + EPS)
    floor = np.median(A[:, 5:1000], axis=1) + EPS
    out["spec_floor"] = np.log(floor)

    amps = {}
    for o in ORDERS:
        a = _peak_at(A, o * f0)
        amps[o] = a
        out[f"ord_{o}x"] = np.log(a + EPS)
        out[f"ord_{o}x_snr"] = np.log(a / floor + EPS)
    one = amps[1] + EPS
    for o in ORDERS:
        if o != 1:
            out[f"ord_{o}x_rel1x"] = np.log(amps[o] / one + EPS)
    harm = np.nansum([amps[o] for o in (2, 3, 4, 5, 6, 7, 8, 9, 10)], axis=0)
    high_harm = np.nansum([amps[o] for o in (4, 5, 6, 7, 8, 9, 10)], axis=0)
    half = np.nansum([amps[o] for o in (0.5, 1.5, 2.5, 3.5)], axis=0)
    out["harm2_10_rel1x"] = np.log(harm / one + EPS)
    out["harm4_10_rel1x"] = np.log(high_harm / one + EPS)
    out["half_rel1x"] = np.log(half / one + EPS)
    out["half_snr"] = np.log(half / floor + EPS)
    out["n_harm_above_floor"] = np.sum([(amps[o] / floor) > 8 for o in (2, 3, 4, 5, 6, 7, 8, 9, 10)], axis=0)
    out["n_half_above_floor"] = np.sum([(amps[o] / floor) > 8 for o in (0.5, 1.5, 2.5, 3.5)], axis=0)
    out["frac_power_1x"] = np.log(amps[1] ** 2 / P[:, 1:].sum(axis=1) + EPS)
    out["frac_power_orders"] = np.log(sum(np.nan_to_num(amps[o]) ** 2 for o in ORDERS) / P[:, 1:].sum(axis=1) + EPS)

    # ---------------- electrical hum look-alike
    out["hum50"] = np.log(A[:, 50] + EPS)
    out["hum100"] = np.log(A[:, 100] + EPS)
    out["f1x_near50"] = np.abs(f0 - 50)
    out["f2x_near100"] = np.abs(2 * f0 - 100)
    out["f1x_near100"] = np.abs(f0 - 100)

    # ---------------- envelope spectrum of the 400-1000 Hz ringing band
    S = np.fft.fft(X, axis=1)
    H = np.zeros(N)
    H[400:1001] = 2.0                         # analytic band-pass (positive freqs only)
    env = np.abs(np.fft.ifft(S * H[None, :], axis=1))
    out["env_kurtosis"] = stats.kurtosis(env, axis=1)
    out["env_crest"] = env.max(axis=1) / (env.mean(axis=1) + EPS)
    E = np.abs(np.fft.rfft(env - env.mean(axis=1, keepdims=True), axis=1))
    efloor = np.median(E[:, 5:400], axis=1) + EPS
    out["env_floor_rel"] = np.log(efloor / (env.mean(axis=1) + EPS))
    b = meta[["bearing_model"]].astype(str).merge(bearings.astype({"bearing_model": str}), on="bearing_model", how="left")
    faults = {"bpfo": b["bpfo_order"].to_numpy() * f0,
              "bpfi": b["bpfi_order"].to_numpy() * f0,
              "bsf": 2 * b["bsf_order"].to_numpy() * f0}
    best = np.zeros(len(X))
    for name, F in faults.items():
        tot = np.zeros(len(X))
        for h in (1, 2, 3):
            e = _peak_at(E, h * F, rel_tol=0.008, abs_tol=1.0)
            r = np.log(e / efloor + EPS)
            out[f"env_{name}_h{h}"] = r
            tot += np.nan_to_num(np.exp(r))
        out[f"env_{name}_sum"] = np.log(tot + EPS)
        best = np.maximum(best, tot)
    out["env_fault_max"] = np.log(best + EPS)
    for s in (-1, 1):
        out[f"env_bpfi_sb{'p' if s > 0 else 'm'}"] = np.log(_peak_at(E, faults["bpfi"] + s * f0, 0.008) / efloor + EPS)
    out["env_1x"] = np.log(_peak_at(E, f0, 0.008) / efloor + EPS)     # shaft-rate modulation (looseness/imbalance)
    out["env_2x"] = np.log(_peak_at(E, 2 * f0, 0.008) / efloor + EPS)

    # ---------------- metadata (raw; categorical handled by the model)
    for c in ["machine_type", "rpm", "load_pct", "power_kw", "bearing_model", "sensor_mount", "age_years", "temperature_c"]:
        out[c] = meta[c].astype(str).to_numpy() if c in ("machine_type", "bearing_model", "sensor_mount") else meta[c].to_numpy()
    out["shaft_hz"] = f0
    return pd.DataFrame(out, index=meta.index)


def features_v2_extra(X: np.ndarray, meta: pd.DataFrame, bearings: pd.DataFrame) -> pd.DataFrame:
    """v2 additions (experiment r1_e002):
    H1 precise order amplitudes: 8x zero-padded Hann FFT (0.125 Hz bins) removes scalloping error
       (up to ~15%) of the 1 Hz-bin estimate -> sharper healthy/imbalance boundary.
    H2 multi-band envelope + band kurtosis: ringing band varies per machine; weak knocks on motor_base.
    H3 orders 11-16X: fan blade / vane tones vs looseness harmonics."""
    X = X.astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    f0 = meta["rpm"].to_numpy(dtype=float) / 60.0
    out: dict[str, np.ndarray] = {}
    PAD = 8
    w = np.hanning(N)
    Az = np.abs(np.fft.rfft(X * w, n=N * PAD, axis=1)) * 2 / w.sum()   # bin j = j/8 Hz
    floor = np.median(Az[:, 5 * PAD:1000 * PAD:PAD], axis=1) + EPS
    amps = {}
    for o in [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]:
        fz = o * f0 * PAD
        a = _peak_at(Az, fz, rel_tol=0.006, abs_tol=2.0)               # tolerance in fine bins
        amps[o] = a
        out[f"z_ord_{o}x"] = np.log(a + EPS)
        out[f"z_ord_{o}x_snr"] = np.log(a / floor + EPS)
    one = amps[1] + EPS
    for o in amps:
        if o != 1:
            out[f"z_ord_{o}x_rel1x"] = np.log(amps[o] / one + EPS)
    out["z_1x_per_f0sq"] = np.log(one) - 2 * np.log(f0)                 # imbalance force ~ speed^2
    out["z_1x_rel_rms"] = np.log(one / (X.std(axis=1) + EPS))
    hi = np.array([np.nan_to_num(amps[o]) for o in range(11, 17)])
    out["z_max_11_16_rel1x"] = np.log(hi.max(axis=0) / one + EPS)
    out["z_argmax_11_16"] = hi.argmax(axis=0) + 11
    integ = np.array([np.nan_to_num(amps[o]) for o in range(2, 17)])
    srt = np.sort(integ, axis=0)
    out["z_top_int_order"] = integ.argmax(axis=0) + 2
    out["z_top1_over_top2"] = np.log((srt[-1] + EPS) / (srt[-2] + EPS))   # one tone (blade) vs many (loose)
    out["z_n_int_above"] = (integ / floor > 8).sum(axis=0)

    # multi-band envelope + band kurtosis
    S = np.fft.fft(X, axis=1)
    b = meta[["bearing_model"]].astype(str).merge(bearings.astype({"bearing_model": str}), on="bearing_model", how="left")
    faults = {"bpfo": b["bpfo_order"].to_numpy() * f0, "bpfi": b["bpfi_order"].to_numpy() * f0,
              "bsf": 2 * b["bsf_order"].to_numpy() * f0}
    best_all = np.full(len(X), -np.inf)
    for lo_f, hi_f in [(300, 600), (500, 800), (700, 1000), (500, 900)]:
        H = np.zeros(N)
        H[lo_f:hi_f + 1] = 2.0
        an = np.fft.ifft(S * H[None, :], axis=1)
        env = np.abs(an)
        tag = f"{lo_f}_{hi_f}"
        out[f"bk_{tag}"] = stats.kurtosis(np.real(an), axis=1)          # band kurtosis (impulsiveness)
        E = np.abs(np.fft.rfft(env ** 2 - (env ** 2).mean(axis=1, keepdims=True), axis=1))
        ef = np.median(E[:, 5:400], axis=1) + EPS
        best = np.full(len(X), -np.inf)
        for name, F in faults.items():
            s = sum(np.nan_to_num(_peak_at(E, h * F, 0.008, 1.0)) for h in (1, 2))
            r = np.log(s / ef + EPS)
            out[f"benv_{name}_{tag}"] = r
            best = np.maximum(best, r)
        out[f"benv_best_{tag}"] = best
        best_all = np.maximum(best_all, best)
    out["benv_best_all"] = best_all
    out["bk_max"] = np.max([out[k] for k in out if k.startswith("bk_")], axis=0)
    return pd.DataFrame(out, index=meta.index)


def _local_snr(E: np.ndarray, freqs: np.ndarray, res: float, tol_rel=0.008, tol_abs=1.0, ring=8.0):
    """Peak of E near freqs (Hz) divided by the median of E in a +-ring Hz neighbourhood
    (excluding the peak window). E bins are `res` Hz wide."""
    n, m = E.shape
    pk = _peak_at(E, freqs / res, rel_tol=tol_rel, abs_tol=tol_abs / res)
    rb = int(round(ring / res))
    c = np.clip(np.round(freqs / res).astype(int), rb, m - rb - 1)
    idx = c[:, None] + np.arange(-rb, rb + 1)[None, :]
    nb = np.take_along_axis(E, idx, axis=1)
    excl = np.abs(np.arange(-rb, rb + 1)) <= int(np.ceil((tol_abs + 0.008 * freqs.max()) / res))
    loc = np.median(nb[:, ~excl], axis=1) + EPS
    return np.where(freqs / res < m - rb - 1, pk / loc, np.nan)


def features_v3_extra(X: np.ndarray, meta: pd.DataFrame, bearings: pd.DataFrame) -> pd.DataFrame:
    """v3 (experiment r1_e004): sharper bearing detector for weak knocks (70% of missed bearing
    faults are motor_base). 4x zero-padded squared-envelope spectrum, local-floor SNR per harmonic,
    comb score over harmonics 1-5, BPFI with +-1X sidebands."""
    X = X.astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    f0 = meta["rpm"].to_numpy(dtype=float) / 60.0
    b = meta[["bearing_model"]].astype(str).merge(bearings.astype({"bearing_model": str}), on="bearing_model", how="left")
    faults = {"bpfo": b["bpfo_order"].to_numpy() * f0, "bpfi": b["bpfi_order"].to_numpy() * f0,
              "bsf": 2 * b["bsf_order"].to_numpy() * f0}
    S = np.fft.fft(X, axis=1)
    out: dict[str, np.ndarray] = {}
    PAD, res = 4, 0.25
    comb_best = np.full(len(X), -np.inf)
    for lo_f, hi_f in [(400, 1000), (450, 950)]:
        H = np.zeros(N)
        H[lo_f:hi_f + 1] = 2.0
        env2 = np.abs(np.fft.ifft(S * H[None, :], axis=1)) ** 2
        env2 = env2 - env2.mean(axis=1, keepdims=True)
        E = np.abs(np.fft.rfft(env2 * np.hanning(N), n=N * PAD, axis=1))
        tag = f"{lo_f}_{hi_f}"
        for name, F in faults.items():
            snrs = [np.log(_local_snr(E, h * F, res)) for h in range(1, 6)]
            snrs = np.array(snrs)
            for h in (1, 2, 3):
                out[f"c_{name}_h{h}_{tag}"] = snrs[h - 1]
            comb = np.nanmean(np.clip(snrs, 0, None), axis=0)            # avg positive log-SNR over harmonics
            out[f"c_{name}_comb_{tag}"] = comb
            out[f"c_{name}_nharm_{tag}"] = np.nansum(snrs > np.log(3), axis=0)
            comb_best = np.maximum(comb_best, comb)
        sb = np.log(_local_snr(E, faults["bpfi"] - f0, res)) + np.log(_local_snr(E, faults["bpfi"] + f0, res))
        out[f"c_bpfi_sb_{tag}"] = sb
        out[f"c_ftf_mod_{tag}"] = np.log(_local_snr(E, b["ftf_order"].to_numpy() * f0, res))
        out[f"c_1x_{tag}"] = np.log(_local_snr(E, f0, res))
    out["c_comb_best"] = comb_best
    return pd.DataFrame(out, index=meta.index)


def _interp(A: np.ndarray, pos: np.ndarray) -> np.ndarray:
    lo = np.clip(np.floor(pos).astype(int), 0, A.shape[1] - 2)
    fr = np.clip(pos - lo, 0, 1)
    return np.take_along_axis(A, lo, 1) * (1 - fr) + np.take_along_axis(A, lo + 1, 1) * fr


def features_v4_extra(X: np.ndarray, meta: pd.DataFrame, bearings: pd.DataFrame) -> pd.DataFrame:
    """v4 (experiment r1_e006): measured shaft speed deviates from the tachometer by up to +-1%
    (1-99% quantiles 0.990-1.010), beyond the +-0.6-0.8% windows of v1/v2. Estimate the true shaft
    frequency f0_hat by harmonic-sum search over +-1.5%, then measure orders and bearing fault lines at
    f0_hat with tight windows; plus a wide +-2% search around the nominal fault frequencies."""
    X = X.astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    f0 = meta["rpm"].to_numpy(dtype=float) / 60.0
    n = len(X)
    out: dict[str, np.ndarray] = {}
    PAD = 16
    w = np.hanning(N)
    Az = np.abs(np.fft.rfft(X * w, n=N * PAD, axis=1)) * 2 / w.sum()      # 1/16 Hz bins
    ratios = np.linspace(0.985, 1.015, 241)
    score = np.zeros((n, len(ratios)))
    for k in range(1, 7):
        pos = (k * f0[:, None] * ratios[None, :]) * PAD
        pos = np.minimum(pos, Az.shape[1] - 2)
        score += np.log(_interp(Az, pos) + 1e-7)
    r_hat = ratios[score.argmax(axis=1)]
    f0h = f0 * r_hat
    out["f0_ratio_hat"] = r_hat
    out["f0_fit_sharp"] = score.max(axis=1) - np.median(score, axis=1)    # how well harmonics lock
    floor = np.median(Az[:, 5 * PAD:1000 * PAD:PAD], axis=1) + EPS
    amps = {}
    for o in [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
        a = _peak_at(Az, o * f0h * PAD, rel_tol=0.0015, abs_tol=1.5)
        amps[o] = a
        out[f"h_ord_{o}x"] = np.log(a + EPS)
        out[f"h_ord_{o}x_snr"] = np.log(a / floor + EPS)
    one = amps[1] + EPS
    for o in amps:
        if o != 1:
            out[f"h_ord_{o}x_rel1x"] = np.log(amps[o] / one + EPS)
    integ = np.array([np.nan_to_num(amps[o]) for o in range(2, 13)])
    half = np.array([np.nan_to_num(amps[o]) for o in (0.5, 1.5, 2.5, 3.5)])
    out["h_harm2_12_rel1x"] = np.log(integ.sum(0) / one + EPS)
    out["h_harm4_12_rel1x"] = np.log(integ[2:].sum(0) / one + EPS)
    out["h_half_rel1x"] = np.log(half.sum(0) / one + EPS)
    out["h_half_snr"] = np.log(half.sum(0) / floor + EPS)
    out["h_n_int_above"] = (integ / floor > 8).sum(0)
    out["h_n_half_above"] = (half / floor > 8).sum(0)
    tot = (Az[:, PAD:1000 * PAD] ** 2).sum(1) + EPS
    out["h_frac_1x"] = np.log(amps[1] ** 2 * PAD * 1.5 / tot + EPS)
    out["h_1x_per_f0sq"] = np.log(one) - 2 * np.log(f0h)

    # envelope at fault lines of the measured speed
    b = meta[["bearing_model"]].astype(str).merge(bearings.astype({"bearing_model": str}), on="bearing_model", how="left")
    ords = {"bpfo": b["bpfo_order"].to_numpy(), "bpfi": b["bpfi_order"].to_numpy(), "bsf": 2 * b["bsf_order"].to_numpy()}
    S = np.fft.fft(X, axis=1)
    EP = 8
    for lo_f, hi_f, tag in [(400, 1000, "w"), (300, 1000, "x")]:
        H = np.zeros(N)
        H[lo_f:hi_f + 1] = 2.0
        env2 = np.abs(np.fft.ifft(S * H[None, :], axis=1)) ** 2
        env2 -= env2.mean(axis=1, keepdims=True)
        E = np.abs(np.fft.rfft(env2 * w, n=N * EP, axis=1))
        ef = np.median(E[:, 5 * EP:400 * EP], axis=1) + EPS
        best_t, best_w = np.full(n, -np.inf), np.full(n, -np.inf)
        for name, o in ords.items():
            hs = []
            for h in (1, 2, 3):
                F = h * o * f0h
                v = np.log(_peak_at(E, F * EP, rel_tol=0.002, abs_tol=1.5) / ef + EPS)
                out[f"e_{name}_h{h}_{tag}"] = v
                hs.append(v)
            comb = np.nanmean(np.clip(np.array(hs), 0, None), 0)
            out[f"e_{name}_comb_{tag}"] = comb
            best_t = np.maximum(best_t, np.nan_to_num(hs[0], nan=-9))
            wide = np.log(_peak_at(E, o * f0 * EP, rel_tol=0.02, abs_tol=1.5) / ef + EPS)
            out[f"e_{name}_wide_{tag}"] = wide
            best_w = np.maximum(best_w, wide)
        out[f"e_best_tight_{tag}"] = best_t
        out[f"e_best_wide_{tag}"] = best_w
        sb = (_peak_at(E, (ords["bpfi"] * f0h - f0h) * EP, 0.002, 1.5) + _peak_at(E, (ords["bpfi"] * f0h + f0h) * EP, 0.002, 1.5))
        out[f"e_bpfi_sb_{tag}"] = np.log(sb / ef + EPS)
        out[f"e_1x_{tag}"] = np.log(_peak_at(E, f0h * EP, 0.002, 1.5) / ef + EPS)
    return pd.DataFrame(out, index=meta.index)


def _local_snr_rows(E: np.ndarray, freqs: np.ndarray, res: float, tol_rel=0.003, tol_abs=0.75, ring=8.0):
    """Like _local_snr, but the excluded peak window is set PER ROW (the v3 helper sized it from the
    chunk's max frequency, which made harmonics >= 3 NaN chunk-wide and features chunk-dependent).
    Returns peak(E near freqs) / median(E in +-ring Hz excluding the peak window); NaN out of range."""
    n, m = E.shape
    rb = int(round(ring / res))
    ok = np.isfinite(freqs) & (freqs / res < m - rb - 1) & (freqs / res > rb)
    fq = np.where(ok, freqs, rb * res + 1.0)
    pk = _peak_at(E, fq / res, rel_tol=tol_rel, abs_tol=tol_abs / res)
    c = np.round(fq / res).astype(int)
    offs = np.arange(-rb, rb + 1)
    nb = np.take_along_axis(E, c[:, None] + offs[None, :], axis=1).astype(float)
    excl = np.ceil(np.maximum(tol_abs, tol_rel * fq) / res).astype(int) + 2
    nb[np.abs(offs)[None, :] <= excl[:, None]] = np.nan
    loc = np.nanmedian(nb, axis=1) + EPS
    return np.where(ok, pk / loc, np.nan)


V5_BEARING = ["v5b_band_150_400", "v5b_band_250_1000", "v5b_band_500_900", "v5b_ring_minus_low", "v5b_hump48",
              "v5b_comb8_bpfo", "v5b_comb8_bpfi", "v5b_comb8_bsf", "v5b_comb8_best", "v5b_comb8_best_500_1000",
              "v5b_comb8_nharm", "v5b_envmax_any"]
V5_KNOCK = ["v5k_env_kurt", "v5k_log_env_kurt", "v5k_kurt_gt10", "v5k_top_frac", "v5k_resid_kurt", "v5k_max_p99",
            "v5k_n_events", "v5k_impulse_minus_period"]


def features_v5_extra(X: np.ndarray, meta: pd.DataFrame, bearings: pd.DataFrame, f0h: np.ndarray) -> pd.DataFrame:
    """v5 (experiments r1_e014+; slice diagnosis 2026-12-03). Label-free, per-row.
    v5b_*: wider/lower ringing bands (150-400, 250-1000, 500-900 Hz) + ring-vs-low-band contrast + resonance
           hump prominence; multi-harmonic comb (h = 1..8, local-floor SNR) at BPFO / BPFI / 2*BSF x f0_hat in
           the squared-envelope spectrum (250-1000 and 500-1000 Hz demodulation); strongest envelope line.
    v5k_*: process-knock guard: an isolated single impact (healthy) has huge envelope kurtosis and max/p99,
           with energy concentrated in one event and no periodic comb; a bearing fault is a steady train."""
    from scipy.ndimage import uniform_filter1d
    X = X.astype(np.float64)
    X = X - X.mean(axis=1, keepdims=True)
    n = len(X)
    out: dict[str, np.ndarray] = {}
    w = np.hanning(N)
    P = np.abs(np.fft.rfft(X * w, axis=1)) ** 2
    band = lambda a, b: np.log(P[:, a:b].sum(axis=1) + EPS)
    out["v5b_band_150_400"], out["v5b_band_250_1000"] = band(150, 400), band(250, 1000)
    out["v5b_band_500_900"] = band(500, 900)
    out["v5b_ring_minus_low"] = out["v5b_band_500_900"] - band(20, 150)
    lp = np.log(P[:, 250:1020] + 1e-14)
    sm = uniform_filter1d(lp, 48, axis=1)
    out["v5b_hump48"] = sm[:, 48:-48].max(axis=1) - np.median(lp, axis=1)

    b = meta[["bearing_model"]].astype(str).merge(bearings.astype({"bearing_model": str}), on="bearing_model", how="left")
    faults = {"bpfo": b["bpfo_order"].to_numpy() * f0h, "bpfi": b["bpfi_order"].to_numpy() * f0h,
              "bsf": 2 * b["bsf_order"].to_numpy() * f0h}
    S = np.fft.fft(X, axis=1)
    PAD, res = 4, 0.25
    for (lo_f, hi_f), tag in [((250, 1000), ""), ((500, 1000), "_500_1000")]:
        H = np.zeros(N)
        H[lo_f:hi_f + 1] = 2.0
        env = np.abs(np.fft.ifft(S * H[None, :], axis=1))
        e2 = env ** 2
        E = np.abs(np.fft.rfft((e2 - e2.mean(axis=1, keepdims=True)) * w, n=N * PAD, axis=1))
        best, best_n = np.full(n, -np.inf), np.zeros(n)
        for name, Ff in faults.items():
            snr = []
            for h in range(1, 9):
                fq = h * Ff
                v = np.log(_local_snr_rows(E, fq, res))
                v[fq > min(hi_f - lo_f, 900)] = np.nan
                snr.append(v)
            snr = np.array(snr)
            comb = np.nansum(np.clip(snr, 0, None), axis=0)
            if not tag:
                out[f"v5b_comb8_{name}"] = comb
            best = np.maximum(best, comb)
            best_n = np.maximum(best_n, np.nansum(snr > np.log(3), axis=0))
        out[f"v5b_comb8_best{tag}"] = best
        if tag:
            continue
        out["v5b_comb8_nharm"] = best_n
        out["v5b_envmax_any"] = np.log(E[:, 20:1600].max(axis=1) / (np.median(E[:, 20:1600], axis=1) + EPS))
        # ---- process-knock guard on the 250-1000 Hz envelope
        k = stats.kurtosis(env, axis=1)
        out["v5k_env_kurt"] = k
        out["v5k_log_env_kurt"] = np.log(k + 3.0)
        out["v5k_kurt_gt10"] = (k > 10).astype(np.int8)
        am = e2.argmax(axis=1)
        idx = np.clip(am[:, None] + np.arange(-8, 9)[None, :], 0, N - 1)
        out["v5k_top_frac"] = np.take_along_axis(e2, idx, 1).sum(1) / (e2.sum(1) + EPS)
        mask = np.ones_like(env, dtype=bool)
        np.put_along_axis(mask, np.clip(am[:, None] + np.arange(-16, 17)[None, :], 0, N - 1), False, 1)
        em = np.where(mask, env, np.nan)
        mu, sd = np.nanmean(em, 1), np.nanstd(em, 1) + EPS
        out["v5k_resid_kurt"] = np.nanmean(((em - mu[:, None]) / sd[:, None]) ** 4, 1) - 3
        out["v5k_max_p99"] = env.max(1) / (np.percentile(env, 99, axis=1) + EPS)
        thr = 3 * np.median(env, 1, keepdims=True)
        out["v5k_n_events"] = ((env[:, 1:-1] > env[:, :-2]) & (env[:, 1:-1] >= env[:, 2:]) & (env[:, 1:-1] > thr)).sum(1)
        out["v5k_impulse_minus_period"] = out["v5k_log_env_kurt"] - best
    return pd.DataFrame(out, index=meta.index)[V5_BEARING + V5_KNOCK]


def build_v5(split: str, chunk: int = 500, src_dir=None) -> pd.DataFrame:
    """v5 = v4 parquet (from src_dir, default data/processed) + features_v5_extra (uses v4's f0_ratio_hat)."""
    F4 = pd.read_parquet((src_dir or OUT) / f"r1_{split}_v4.parquet")
    X = np.load(RAW / f"{split}_vibration.npy", allow_pickle=False, mmap_mode="r")
    meta = pd.read_csv(RAW / f"{split}_machines.csv")
    bearings = pd.read_csv(RAW / "bearings.csv")
    assert len(X) == len(meta) == len(F4) and (F4["id"].values == meta["id"].values).all()
    f0h = meta["rpm"].to_numpy(float) / 60.0 * F4["f0_ratio_hat"].to_numpy()
    parts = [features_v5_extra(np.asarray(X[i:i + chunk]), meta.iloc[i:i + chunk], bearings, f0h[i:i + chunk])
             for i in range(0, len(meta), chunk)]
    V = pd.concat(parts)
    cols = [c for c in F4.columns if c != "label"]
    F = pd.concat([F4[cols].reset_index(drop=True), V.reset_index(drop=True)], axis=1)
    if "label" in F4:
        F["label"] = F4["label"].values
    return F


def build(split: str, chunk: int = 2000, version: str = "v1") -> pd.DataFrame:
    X = np.load(RAW / f"{split}_vibration.npy", allow_pickle=False, mmap_mode="r")
    meta = pd.read_csv(RAW / f"{split}_machines.csv")
    bearings = pd.read_csv(RAW / "bearings.csv")
    assert len(X) == len(meta)
    def one(i):
        xs, ms = np.asarray(X[i:i + chunk]), meta.iloc[i:i + chunk]
        f = features_chunk(xs, ms, bearings)
        if version in ("v2", "v3", "v4"):
            f = pd.concat([f, features_v2_extra(xs, ms, bearings)], axis=1)
        if version == "v4":
            f = pd.concat([f, features_v4_extra(xs, ms, bearings)], axis=1)
        if version == "v3":
            f = pd.concat([f, features_v3_extra(xs, ms, bearings)], axis=1)
        return f
    parts = [one(i) for i in range(0, len(meta), chunk)]
    F = pd.concat(parts)
    F.insert(0, "id", meta["id"].values)
    if "label" in meta:
        F["label"] = meta["label"].values
    return F


def main():
    import sys
    import time
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        t = time.time()
        F = build_v5(split) if version == "v5" else build(split, chunk=500, version=version)
        F.to_parquet(OUT / f"r1_{split}_{version}.parquet", index=False)
        print(f"{split}: {F.shape} in {time.time() - t:.1f}s, NaN cols: "
              f"{F.columns[F.isna().any()].tolist()}")


if __name__ == "__main__":
    main()
