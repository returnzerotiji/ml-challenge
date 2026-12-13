"""Overnight Block 1: where does the e012 CNN beat / lose to the e001 GBDT? (aggregates only)

Usage:  python -m research.modelling.r2_forensics_cnn_gbdt
  1. per-class OOF F1 / recall of both models (raw argmax) and complementarity (one right, other wrong)
  2. fishing-type and stationary-state confusion blocks for both models
  3. test-vs-OOF predicted share ratio per class for both models (shift sensitivity)
  4. CNN channel-group permutation importance on fold 0 (fold-0 model retrained deterministically = e012 fold 0)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from src.ensemble.nested_blend_cw import load_members
from src.utils.core import ROOT

FISH = ["trawling", "longlining", "purse_seining", "research_survey"]
STAT = ["at_anchor", "rendezvous_wait", "drifting_breakdown", "fuel_transfer"]


def main():
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(["r2_e001_lgbm_base", "r2_e012_seqnet"])
    cl = np.array(recs[0]["classes"])
    K = len(cl)
    G, C = Ps[0].argmax(1), Ps[1].argmax(1)
    t = pd.DataFrame({"gbdt_F1": f1_score(y, G, labels=range(K), average=None),
                      "cnn_F1": f1_score(y, C, labels=range(K), average=None),
                      "gbdt_rec": recall_score(y, G, labels=range(K), average=None, zero_division=0),
                      "cnn_rec": recall_score(y, C, labels=range(K), average=None, zero_division=0)}, index=cl)
    yy = pd.Series(cl[y])
    t["cnn_only_right_%"] = pd.Series(((C == y) & (G != y)).astype(float)).groupby(yy.values).mean().reindex(cl) * 100
    t["gbdt_only_right_%"] = pd.Series(((G == y) & (C != y)).astype(float)).groupby(yy.values).mean().reindex(cl) * 100
    gt, ct = Ts[0].argmax(1), Ts[1].argmax(1)
    for name, o, te in (("gbdt", G, gt), ("cnn", C, ct)):
        t[f"{name}_test/oof"] = (np.bincount(te, minlength=K) / len(te)) / np.maximum(np.bincount(o, minlength=K) / len(o), 1e-4)
    t["cnn-gbdt_F1"] = t.cnn_F1 - t.gbdt_F1
    print(f"raw OOF macro-F1: GBDT {f1_score(y, G, average='macro'):.4f} | CNN {f1_score(y, C, average='macro'):.4f} | "
          f"agree {np.mean(G == C):.3f} | oracle (either right) {np.mean((G == y) | (C == y)):.3f} vs "
          f"acc GBDT {np.mean(G == y):.3f} CNN {np.mean(C == y):.3f}")
    print(t.round(3).sort_values("cnn-gbdt_F1").to_string())
    idx = {c: i for i, c in enumerate(cl)}
    for gname, group in (("FISHING", FISH), ("STATIONARY", STAT)):
        ii = [idx[c] for c in group]
        for mname, pr in (("GBDT", G), ("CNN", C)):
            m = np.isin(y, ii)
            cm = confusion_matrix(y[m], np.where(np.isin(pr[m], ii), pr[m], -1), labels=ii + [-1])
            print(f"\n{gname} block, {mname} (rows=label, cols=pred, last col=outside group):")
            print(pd.DataFrame(cm[:len(ii)], index=[c[:12] for c in group], columns=[c[:8] for c in group] + ["other"]).to_string())

    # 4. channel-group permutation importance (fold 0)
    import torch
    from src.models.r2_seqnet import CACHE, train_predict
    z = np.load(CACHE / "r2_seq_train.npz")
    chans = list(z["channels"])
    order = pd.read_parquet(ROOT / "data/processed/r2_train_v1.parquet", columns=["id"]).id.to_numpy()
    pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"]).loc[order].to_numpy()
    S, lens, st = z["S"][pos], z["lens"][pos], z["static"][pos]
    tr, va = np.where(fold_of != 0)[0], np.where(fold_of == 0)[0]
    pv, _, model, predict = train_predict(S, lens, st, y.astype(np.int64), tr, va, [], K, 42, 14, "cuda",
                                          return_model=True)
    ref = Ps[1][va]
    print(f"\nfold-0 retrain vs registered e012 fold 0: max |diff| {np.abs(pv - ref).max():.2e}")
    base = f1_score(y[va], pv.argmax(1), average="macro")
    groups = {
        "kinematics": ["sog", "log_dt_min", "dcog_sin", "dcog_cos", "moving", "impl", "spd_mis", "t_frac"],
        "heading/rot": ["hd_cog", "hd_na", "rot", "rot_na"],
        "nav_status": [c for c in chans if c.startswith("nav_")],
        "AIS/receiver": ["msg18", "msg3", "is_T", "is_A", "rssi", "dim_change"],
        "geography": ["shore", "depth", "dport_min", "dport_anch", "dport_fish", "dport_comm"],
        "destination": ["dest_align", "ddest", "dest_comm", "dest_fish", "dest_anch"],
        "licence/MPA": ["in_mpa", "fishy", "in_sector", "lic_sector", "lic_any", "lic_trawl", "lic_longline", "lic_seine"],
        "environment": ["night", "wind", "wave", "cur", "cur_align"],
        "draught": ["draught_dev", "draught"],
    }
    rng = np.random.default_rng(0)
    Sv, lv, sv = S[va], lens[va], st[va]
    rows = []
    for gname, cols in groups.items():
        ci = [chans.index(c) for c in cols if c in chans]
        Sp = Sv.copy()
        perm = rng.permutation(len(va))
        Sp[:, :, ci] = Sv[perm][:, :, ci]
        pp = predict(Sp, lv, sv)
        rec = recall_score(y[va], pp.argmax(1), labels=range(K), average=None, zero_division=0)
        rec0 = recall_score(y[va], pv.argmax(1), labels=range(K), average=None, zero_division=0)
        drop = pd.Series(rec0 - rec, index=cl)
        rows.append({"group": gname, "n_ch": len(ci), "macroF1_drop": base - f1_score(y[va], pp.argmax(1), average="macro"),
                     "most_hurt": ", ".join(f"{k}:{v:.2f}" for k, v in drop.sort_values(ascending=False).head(3).items())})
    stp = st.copy()
    perm = rng.permutation(len(va))
    pp = predict(Sv, lv, sv[perm])
    rows.append({"group": "static vector", "n_ch": st.shape[1], "macroF1_drop": base - f1_score(y[va], pp.argmax(1), average="macro"),
                 "most_hurt": ""})
    print(f"\nCNN fold-0 permutation importance (base macro-F1 {base:.4f}):")
    print(pd.DataFrame(rows).sort_values("macroF1_drop", ascending=False).to_string(index=False))
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
