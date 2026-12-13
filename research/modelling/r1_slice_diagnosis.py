"""Round 1 targeted slice diagnosis (read-only; no model changes).

Slices (on saved e013 OOF predictions, fold key round1_stratified_kfold_k5_r1_s42_h0.0):
  A. imbalance -> healthy on compressor / conveyor_motor
  B. bearing_fault -> healthy, motor_base vs bearing_housing
  C. bearing_model coverage vs bearings.csv

Usage:  python -m research.modelling.r1_slice_diagnosis   (writes R1_SLICE_DIAGNOSIS.md next to this file)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.r1_vibration import _peak_at
from src.features.registry import LevelResidual
from src.utils.core import ROOT

EXP = "r1_e013_blend_lgb3_cnn10"
RAW = ROOT / "data/raw/round1"
OUT = ROOT / "research/modelling/R1_SLICE_DIAGNOSIS.md"
CL = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
L: list[str] = []


def emit(s=""):
    print(s)
    L.append(s)


def md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    idx = df.index.name or ""
    rows = ["| " + " | ".join([idx] + [str(c) for c in df.columns]) + " |", "|" + "---|" * (len(df.columns) + 1)]
    rows += ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.values)]
    return "\n".join(rows)


def q(s: pd.Series) -> str:
    s = s.dropna()
    return f"{s.quantile(.1):.3f} / {s.median():.3f} / {s.quantile(.9):.3f}" if len(s) else "-"


def group_table(F, groups: dict, cols: list[str]) -> pd.DataFrame:
    """p10 / median / p90 of each col for each group."""
    t = pd.DataFrame({g: [q(F.loc[m, c]) for c in cols] for g, m in groups.items()}, index=cols)
    t.index.name = "feature (p10 / median / p90)"
    t.loc["n"] = [str(int(m.sum())) for m in groups.values()]
    return t


def miss_rate_bins(F, pos_mask, miss_mask, col, bins) -> pd.DataFrame:
    b = pd.cut(F.loc[pos_mask, col], bins)
    g = pd.DataFrame({"bin": b, "miss": miss_mask[pos_mask]}).groupby("bin", observed=True)["miss"]
    out = pd.DataFrame({"n_true_class": g.size(), "n_missed": g.sum(), "miss_rate_%": g.mean() * 100})
    out.index = out.index.astype(str)
    out.index.name = col
    return out


def main():
    F = pd.read_parquet(ROOT / "data/processed/r1_train_v4.parquet")
    o = pd.read_parquet(ROOT / f"artifacts/oof/{EXP}.parquet")
    assert (o.id.values == F.id.values).all()
    P = o[[f"p_{i}" for i in range(5)]].values
    y, p = o.y.values, P.argmax(1)
    F["true"], F["pred"] = np.array(CL)[y], np.array(CL)[p]
    F["p_true"] = P[np.arange(len(y)), y]
    F["p_healthy"] = P[:, 1]
    folds = pd.read_parquet(ROOT / "artifacts/oof/folds_round1_stratified_kfold_k5_r1_s42_h0.0.parquet")
    fo = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()

    # fold-safe level residuals exactly as the model saw them on validation rows
    Xf = F.drop(columns=["id", "label", "true", "pred", "p_true", "p_healthy"]).copy()
    for c in ["machine_type", "sensor_mount", "bearing_model"]:
        Xf[c] = Xf[c].astype(str)
    yenc = F.label.map({c: i for i, c in enumerate(CL)}).to_numpy()
    lr = pd.DataFrame(index=F.index, columns=[f"lr_{t}" for t in LevelResidual.TARGETS], dtype=float)
    for k in range(5):
        tr, va = fo != k, fo == k
        fam = LevelResidual([], [], "multiclass", 42, healthy_code=1).fit(Xf[tr], yenc[tr])
        lr.loc[va] = fam.transform(Xf[va]).values
    F = pd.concat([F, lr], axis=1)

    f0 = F.rpm / 60 * F.f0_ratio_hat
    F["f0_hat_hz"] = f0
    F["d_1x_50hz"] = (f0 - 50).abs()
    F["d_2x_100hz"] = (2 * f0 - 100).abs()
    F["d_1x_100hz"] = (f0 - 100).abs()
    F["d_any_hum"] = np.minimum.reduce([F.d_1x_50hz, F.d_2x_100hz, F.d_1x_100hz])

    emit(f"# Round 1 slice diagnosis (OOF of `{EXP}`, OOF macro-F1 0.96970)\n")
    emit("Groups: **missed** = true class predicted healthy; **caught** = true class predicted correctly; "
         "**healthy ok** = healthy predicted healthy (same slice). Cells are p10 / median / p90. "
         "`lr_*` = fold-safe residual over the machine's predicted healthy level (log units).\n")

    # ---------------------------------------------------------------- A
    emit("## A. imbalance → healthy on compressor / conveyor_motor\n")
    imb, hea = F.true == "imbalance", F.true == "healthy"
    tot = (imb & (F.pred == "healthy")).sum()
    by_type = F[imb].groupby("machine_type").apply(lambda d: pd.Series({
        "n_imbalance": len(d), "missed_as_healthy": int((d.pred == "healthy").sum()),
        "miss_rate_%": (d.pred == "healthy").mean() * 100,
        "missed_confident(p_true<.02)": int(((d.pred == "healthy") & (d.p_true < .02)).sum())}))
    emit(f"All imbalance→healthy: {tot}.\n")
    emit(md(by_type, "{:.2f}") + "\n")
    cols = ["h_ord_1x", "lr_h_ord_1x", "h_ord_1x_snr", "h_frac_1x", "z_1x_rel_rms", "h_harm2_12_rel1x",
            "load_pct", "power_kw", "age_years", "rpm", "f0_hat_hz", "d_1x_50hz", "d_2x_100hz", "p_healthy"]
    for mt in ["compressor", "conveyor_motor"]:
        s = F.machine_type == mt
        miss = s & imb & (F.pred == "healthy")
        groups = {"missed": miss, "caught": s & imb & (F.pred == "imbalance"), "healthy ok": s & hea & (F.pred == "healthy")}
        emit(f"### {mt}\n")
        emit(md(group_table(F, groups, cols)) + "\n")
        for col, bins in [("load_pct", [0, 30, 45, 60, 75, 100]), ("power_kw", [0, 4, 10, 20, 40, 80]),
                          ("age_years", [-0.1, 2, 4, 6, 9, 40]), ("d_1x_50hz", [-0.1, 1, 3, 10, 100]),
                          ("d_2x_100hz", [-0.1, 1, 3, 10, 200])]:
            emit(md(miss_rate_bins(F, s & imb, (F.pred == "healthy").to_numpy(), col, bins), "{:.2f}") + "\n")
        # how separable is the residual in this slice?
        from sklearn.metrics import roc_auc_score
        m2 = s & (imb | hea)
        for c in ["h_ord_1x", "lr_h_ord_1x", "h_frac_1x", "z_1x_rel_rms"]:
            emit(f"- AUC imbalance vs healthy within {mt}, `{c}`: {roc_auc_score(F.true[m2] == 'imbalance', F.loc[m2, c].fillna(-99)):.4f}")
        emit("")

    # ---------------------------------------------------------------- B
    emit("## B. bearing_fault → healthy by sensor_mount\n")
    brg = F.true == "bearing_fault"
    by_m = F[brg].groupby("sensor_mount").apply(lambda d: pd.Series({
        "n_bearing": len(d), "missed_as_healthy": int((d.pred == "healthy").sum()),
        "miss_rate_%": (d.pred == "healthy").mean() * 100,
        "missed_confident(p_true<.02)": int(((d.pred == "healthy") & (d.p_true < .02)).sum())}))
    emit(md(by_m, "{:.2f}") + "\n")

    # raw-signal extras for bearing + healthy rows: FTF modulation, 1X and FTF sidebands, dominant fault type
    bear = pd.read_csv(RAW / "bearings.csv").astype({"bearing_model": str})
    rows = np.where((brg | hea).to_numpy())[0]
    X = np.load(RAW / "train_vibration.npy", allow_pickle=False, mmap_mode="r")
    m = F[["bearing_model"]].astype(str).merge(bear, on="bearing_model", how="left")
    N, EP = 2048, 8
    w = np.hanning(N)
    extra = {k: np.full(len(F), np.nan) for k in
             ["ftf_mod_snr", "bpfo_pk", "bpfi_pk", "bsf_pk", "bpfi_sb1x", "bsf_sbftf", "env2_kurt"]}
    for s0 in range(0, len(rows), 1000):
        ii = rows[s0:s0 + 1000]
        x = np.asarray(X[ii]).astype(np.float64)
        x -= x.mean(1, keepdims=True)
        S = np.fft.fft(x, axis=1)
        H = np.zeros(N)
        H[300:1001] = 2
        env2 = np.abs(np.fft.ifft(S * H, axis=1)) ** 2
        from scipy.stats import kurtosis
        extra["env2_kurt"][ii] = kurtosis(env2, axis=1)
        env2 -= env2.mean(1, keepdims=True)
        E = np.abs(np.fft.rfft(env2 * w, n=N * EP, axis=1))
        ef = np.median(E[:, 5 * EP:400 * EP], axis=1) + 1e-12
        fr = F.rpm.to_numpy()[ii] / 60
        pk = lambda f, tol=0.02: _peak_at(E, f * EP, rel_tol=tol, abs_tol=1.5) / ef
        bpfo, bpfi = m.bpfo_order.to_numpy()[ii] * fr, m.bpfi_order.to_numpy()[ii] * fr
        bsf2, ftf = 2 * m.bsf_order.to_numpy()[ii] * fr, m.ftf_order.to_numpy()[ii] * fr
        extra["bpfo_pk"][ii], extra["bpfi_pk"][ii], extra["bsf_pk"][ii] = pk(bpfo), pk(bpfi), pk(bsf2)
        extra["ftf_mod_snr"][ii] = pk(ftf, 0.03)
        extra["bpfi_sb1x"][ii] = (pk(bpfi - fr) + pk(bpfi + fr)) / 2
        extra["bsf_sbftf"][ii] = (pk(bsf2 - ftf) + pk(bsf2 + ftf)) / 2
    for k, v in extra.items():
        F[k] = np.log(v) if k != "env2_kurt" else v
    F["fault_type_dom"] = np.array(["bpfo", "bpfi", "bsf"])[np.nan_to_num(F[["bpfo_pk", "bpfi_pk", "bsf_pk"]].to_numpy(), nan=-99).argmax(1)]

    cols_b = ["e_best_wide_x", "e_best_wide_w", "env_fault_max", "env_kurtosis", "env_crest", "env2_kurt",
              "kurtosis", "crest", "bk_max", "lr_band_400_1000", "lr_kurtosis", "lr_bk_max", "band_ring_rel",
              "bpfo_pk", "bpfi_pk", "bsf_pk", "ftf_mod_snr", "bpfi_sb1x", "bsf_sbftf", "e_1x_x",
              "temperature_c", "p_healthy"]
    for mount in ["motor_base", "bearing_housing"]:
        s = F.sensor_mount == mount
        groups = {"missed": s & brg & (F.pred == "healthy"), "caught": s & brg & (F.pred == "bearing_fault"),
                  "healthy ok": s & hea & (F.pred == "healthy")}
        emit(f"### {mount}\n")
        emit(md(group_table(F, groups, cols_b)) + "\n")
        dom = pd.DataFrame({g: F.loc[mm, "fault_type_dom"].value_counts() for g, mm in groups.items() if g != "healthy ok"}).fillna(0).astype(int)
        dom.index.name = "strongest envelope line (log-SNR, ±2%)"
        emit(md(dom) + "\n")
        from sklearn.metrics import roc_auc_score
        m2 = s & (brg | hea)
        for c in ["e_best_wide_x", "lr_band_400_1000", "env2_kurt", "ftf_mod_snr", "bpfi_sb1x", "bsf_sbftf", "temperature_c"]:
            emit(f"- AUC bearing vs healthy within {mount}, `{c}`: {roc_auc_score(F.true[m2] == 'bearing_fault', F.loc[m2, c].fillna(-99)):.4f}")
        emit("")
    emit("Missed bearing faults by bearing_model and mount:\n")
    t = F[brg].assign(missed=F.pred[brg] == "healthy").groupby(["bearing_model", "sensor_mount"]).missed.agg(["size", "sum", "mean"])
    t.columns = ["n_bearing", "missed", "miss_rate"]
    t["miss_rate"] *= 100
    t.index = [f"{a} / {b}" for a, b in t.index]
    t.index.name = "bearing_model / mount"
    emit(md(t, "{:.2f}") + "\n")

    # ---------------------------------------------------------------- C
    emit("## C. bearing_model coverage\n")
    tr_m = pd.read_csv(RAW / "train_machines.csv").astype({"bearing_model": str})
    te_m = pd.read_csv(RAW / "test_machines.csv").astype({"bearing_model": str})
    known = set(bear.bearing_model)
    cov = pd.DataFrame({"train_n": tr_m.bearing_model.value_counts(), "test_n": te_m.bearing_model.value_counts()}).fillna(0).astype(int)
    cov["in_bearings_csv"] = [b in known for b in cov.index]
    cov["train_%"] = cov.train_n / len(tr_m) * 100
    cov["test_%"] = cov.test_n / len(te_m) * 100
    cov.index.name = "bearing_model"
    emit(md(cov, "{:.2f}") + "\n")
    emit(f"- Missing from bearings.csv: {sorted(set(cov.index) - known) or 'none'}")
    emit(f"- In bearings.csv but unused: {sorted(known - set(cov.index)) or 'none'}")
    emit(f"- Rarest model share: train {cov['train_%'].min():.2f}%, test {cov['test_%'].min():.2f}% (rare threshold 1%)")
    emit(f"- Missing/odd raw values: {int(tr_m.bearing_model.isna().sum() + te_m.bearing_model.isna().sum())} NaN")
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"\nwritten {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
