"""Cross-worktree ensemble: optional post-hoc partner smoothing (Tab 2), registry record + numbered submission, and a
fresh-process reproduction check. Designs and the nested evaluation live in research.modelling.xwt_ensemble.

Partner smoothing (Tab 2, research/modelling/r2_tab_smooth.py on exp/wt-tab; lam 0.5 declared there before use):
for every ship with sustained-contact partners N(a), P'(a) = (1 - lam) P(a) + lam * mean_{b in N(a)} P(b), applied to
the FINAL class-weighted probabilities. OOF rows use same-fold partners only (a partner's OOF prediction never comes
from a model trained on the ship's own label); test rows use test-test partners. Pairs: ../hack4hack-wt-tab
data/processed/r2_pairs_{train,bb}.parquet (built from raw pings by src.features.r2_pairs on exp/wt-tab).

  python -m research.modelling.xwt_submit score <design>[+ps] ...       gate line (design must be in DESIGNS)
  python -m research.modelling.xwt_submit compare <design>[+ps]         bootstrap vs submission003/004, class mix
  python -m research.modelling.xwt_submit write <design>[+ps] <exp_id> --note "..."
  python -m research.modelling.xwt_submit repro <design>[+ps] <submission csv>
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import json

import numpy as np
import pandas as pd
from scipy import sparse

from research.modelling import xwt_ensemble as X
from src import run_cv
from src.ensemble.nested_blend_cw import fast_f1
from src.evaluation.decisions import record_decision
from src.utils import core

PAIRS_TRAIN = X.WT_TAB / "data/processed/r2_pairs_train.parquet"
PAIRS_BB = X.WT_TAB / "data/processed/r2_pairs_bb.parquet"
LAM = 0.5


def adjacency(ids, pairs, group=None):
    """Tab 2 r2_tab_smooth.adjacency (same arithmetic)."""
    pos = pd.Series(np.arange(len(ids)), index=ids)
    a, b = pos.reindex(pairs.a.astype(str)).to_numpy(), pos.reindex(pairs.b.astype(str)).to_numpy()
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok].astype(int), b[ok].astype(int)
    if group is not None:
        same = group[a] == group[b]
        a, b = a[same], b[same]
    n = len(ids)
    A = sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def smooth(P, A, lam):
    """Tab 2 r2_tab_smooth.smooth (same arithmetic)."""
    deg = np.asarray(A.sum(1)).ravel()
    nb = A @ P
    out = P.copy()
    has = deg > 0
    out[has] = (1 - lam) * P[has] + lam * nb[has] / deg[has, None]
    return out


def pairsmooth(R, lam=LAM):
    D = X._data()
    ids, tids, y, fo = D["ids"].astype(str), D["tids"].astype(str), D["y"], D["fold"]
    if "A" not in _BASE:
        ptr = pd.read_parquet(PAIRS_TRAIN)
        pbb = pd.read_parquet(PAIRS_BB)
        pbb = pbb[(pbb.split_a == "test") & (pbb.split_b == "test")]
        _BASE["A"] = adjacency(ids, ptr, fo), adjacency(tids, pbb)
    A_oof, A_te = _BASE["A"]
    S, St = smooth(R["adj"], A_oof, lam), smooth(R["test_adj"], A_te, lam)
    pred = S.argmax(1)
    per = np.array([fast_f1(y[fo == k], pred[fo == k], 18) for k in range(5)])
    print(f"  pair smoothing lam {lam}: same-fold edges {A_oof.nnz // 2}, test-test edges {A_te.nnz // 2}; "
          f"changed OOF {int((pred != R['pred']).sum())}, test {int((St.argmax(1) != R['test_pred']).sum())}")
    out = dict(R, design=R["design"] + "+ps", score=fast_f1(y, pred, 18), per=per, pred=pred, adj=S, test_adj=St,
               test_pred=St.argmax(1))
    return out


_BASE: dict = {}


_KNN: dict = {}


def knn_smooth(R, k, beta):
    """P <- (1 - beta) P + beta * distance-weighted mean of the k nearest neighbours' P (same fold on OOF rows, test
    ships on test), V7 numeric features standardised within each sea (Bay of Bengal: 40,000-row pool)."""
    from sklearn.neighbors import NearestNeighbors
    from research.modelling.r2_tabdiv import CATS, data
    D = X._data()
    y, fo = D["y"], D["fold"]
    if k not in _KNN:
        tr, te, un, *_ = data()
        num = [c for c in tr.columns if c not in CATS]
        A, BB, T = tr[num].to_numpy(float), pd.concat([un[num], te[num]]).to_numpy(float), te[num].to_numpy(float)
        def z(M, ref):
            mu, sd = np.nanmean(ref, 0), np.nanstd(ref, 0)
            return np.nan_to_num((M - mu) / np.where(sd > 0, sd, 1.0))
        Z, ZT = z(A, A), z(T, BB)
        graphs = []
        for rows in [np.where(fo == f)[0] for f in range(5)] + [None]:
            M = ZT if rows is None else Z[rows]
            d, ix = NearestNeighbors(n_neighbors=k + 1).fit(M).kneighbors(M)
            w = 1.0 / (d[:, 1:] + 1e-6)
            graphs.append((rows, ix[:, 1:], w / w.sum(1, keepdims=True)))
        _KNN[k] = graphs
    out, outT = R["adj"].copy(), None
    for rows, ix, w in _KNN[k]:
        P = R["test_adj"] if rows is None else R["adj"][rows]
        Pn = (1 - beta) * P + beta * (P[ix] * w[..., None]).sum(1)
        if rows is None:
            outT = Pn
        else:
            out[rows] = Pn
    pred = out.argmax(1)
    per = np.array([fast_f1(y[fo == f], pred[fo == f], 18) for f in range(5)])
    print(f"  knn k {k} beta {beta}: changed OOF {int((pred != R['pred']).sum())}, test "
          f"{int((outT.argmax(1) != R['test_pred']).sum())}", flush=True)
    return dict(R, adj=out, test_adj=outT, pred=pred, test_pred=outT.argmax(1), score=fast_f1(y, pred, 18), per=per)


def evaluate(name):
    base, ps = (name[:-3], True) if name.endswith("+ps") else (name, False)
    if ps:
        X.DESIGNS.setdefault(name, dict(X.DESIGNS[base], pairsmooth=LAM))
    spec = X.DESIGNS[base]
    if spec.get("em"):                                # submission011: EM label shift + expected macro-F1 decisions
        from research.modelling import r2_em_f1
        return r2_em_f1.evaluate(base)
    if "cap" in spec:     # submission008 designs: pair smoothing (lam) BEFORE the test-only band cap (spec marg 0)
        key = json.dumps({k: spec.get(k) for k in ("fam", "step", "fixed", "minw", "damp", "fit", "rules", "marg", "comb", "stack", "combos", "ovr", "adv", "extra", "ovr_classes", "ovr_fixed")},
                         sort_keys=True, default=str)
        if key not in _BASE:                          # one nested evaluation per structure, shared by its variants
            if spec.get("adv"):                       # final cascade stage 3: importance-weighted multipliers
                from research.modelling import r2_adv
                _BASE[key] = r2_adv.evaluate(base)
            elif spec.get("ovr"):                     # final cascade stage 2: rare-class specialists
                from research.modelling import r2_ovr
                _BASE[key] = r2_ovr.evaluate(base)
            elif spec.get("stack"):                   # submission012: per-class L2 meta-stacker
                from research.modelling import r2_stack
                _BASE[key] = r2_stack.evaluate(base)
            else:
                _BASE[key] = X.evaluate(base)
        R = dict(_BASE[key], design=base)
        if spec.get("avg14"):                         # final-shot fallback: 50/50 with submission014's matrix
            from research.modelling import r2_ovr
            R14 = r2_ovr.evaluate("OVR14_fixed")
            A_, AT_ = (R["adj"] + R14["adj"]) / 2, (R["test_adj"] + R14["test_adj"]) / 2
            D_ = X._data()
            pr = A_.argmax(1)
            R = dict(R, adj=A_, test_adj=AT_, pred=pr, test_pred=AT_.argmax(1), score=fast_f1(D_["y"], pr, 18),
                     per=np.array([fast_f1(D_["y"][D_["fold"] == k], pr[D_["fold"] == k], 18) for k in range(5)]))
        if spec.get("lam", 0) > 0:
            R = dict(pairsmooth(R, spec["lam"]), design=base)
        if "knn" in spec:
            R = dict(knn_smooth(R, spec["knn"]["k"], spec["knn"]["beta"]), design=base)
        if "mlp" in spec:                             # submission018: test-side blend with an external MLP
            Mx = pd.read_parquet(spec["mlp"]["path"]).set_index("id")
            Pm = Mx.loc[X._data()["tids"].astype(str), [f"p_{i}" for i in range(18)]].to_numpy(float)
            w = float(spec["mlp"]["w"])
            Tm = (1 - w) * R["test_adj"] + w * Pm
            Tm = Tm / Tm.sum(1, keepdims=True)
            R = dict(R, test_adj=Tm, test_pred=Tm.argmax(1))
        MT = X.band_control(R["test_adj"], iters=spec.get("cap_iters", 400), step=spec.get("cap_step", 0.3),
                            bands=spec["cap"], max_class=spec["max_class"])
        if "align" in spec:                           # Candidate B: prior alignment toward a target derived from
            s9 = np.bincount(MT.argmax(1), minlength=18) / len(MT) * 100      # the capped (submission009) mix
            t = X.prior_target(s9, [str(c) for c in X._data()["classes"]])
            MT = X.marginal_control(R["test_adj"], t / 100.0, iters=spec["align"]["iters"], step=spec["align"]["step"])
            R = dict(R, prior_target=t.tolist(), s9=s9.tolist())
        return dict(R, test_adj=MT / MT.sum(1, keepdims=True), test_pred=MT.argmax(1))
    R = X.evaluate(base)
    return pairsmooth(R) if ps else R


def labels_in_sample_order(R):
    D = X._data()
    cl = np.array([str(c) for c in D["classes"]])
    sample = pd.read_csv(core.ROOT / "data/raw/round2/sample_submission.csv", dtype=str)
    lab = pd.Series(cl[R["test_pred"]], index=D["tids"].astype(str))
    return sample.id.to_numpy(), lab.reindex(sample.id).to_numpy()


def write(name, exp_id, note):
    reg = core.read_jsonl(run_cv.REGISTRY)
    if any(r["exp_id"] == exp_id for r in reg):
        raise SystemExit(f"{exp_id} already registered")
    R = X.summarise(evaluate(name))
    reason = (f"xwt gate: nested {R['score']:.4f} ({R['d4']:+.4f} vs submission004, folds better {R['better4']}/5; "
              f"{R['d3']:+.4f} vs submission003, {R['better3']}/5), max {R['max_class']} {R['max_share']:.1f}%, "
              f"research {R['research']:.1f}%")
    if not R["pass"]:
        record_decision(exp_id, "KILLED", reason, "round2")
        raise SystemExit("gate FAILED: nothing written")
    base = [r for r in reg if r["exp_id"] == X.SUB4][-1]
    inc_t = pd.read_parquet(core.ROOT / base["artifacts"]["test"])
    pc = [c for c in inc_t.columns if c.startswith("p_")]
    D = X._data()
    ids, tids, y = D["ids"].astype(str), D["tids"].astype(str), D["y"]
    oof_path = core.ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": ids}), pd.DataFrame(R["adj"], columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te_path = core.ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    te = pd.concat([pd.DataFrame({"id": tids}), pd.DataFrame(R["test_adj"], columns=pc)], axis=1)
    te.to_parquet(te_path, index=False)
    spec = X.DESIGNS[name[:-3] if name.endswith("+ps") else name]
    src = json.loads((X.OUT / "aligned.json").read_text())["sources"]
    rec = copy.deepcopy({k: base[k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                              "validation", "config")})
    rec.update({"exp_id": exp_id, **core.run_metadata(), "model": "xwt nested blend + evidence rules + class weights"
                + (" + pair smoothing" if name.endswith("+ps") else ""), "design": name,
                "families": spec["fam"], "rules": spec["rules"], "pairsmooth_lam": LAM if name.endswith("+ps") else None,
                "members": sorted({m for f in spec["fam"] for m in f}),
                "member_sources": {m: src[m] for f in spec["fam"] for m in f},
                "family_weights": [float(x) for x in R["weights"]],
                "fold_family_weights": [[float(x) for x in fw] for fw in R["fold_weights"]],
                "class_weights": np.round(R["cw"], 6).tolist(), "aligned_sha": X._sha(X.ALIGNED),
                "gate": {"bar": X.BAR, "nested": R["score"], "folds_better_sub4": R["better4"],
                         "folds_better_sub3": R["better3"], "max_share": R["max_share"], "research": R["research"]},
                "fold_scores": [{"repeat": 0, "fold": i, "score": float(s)} for i, s in enumerate(R["per"])],
                "oof_score": float(R["score"]), "nested_score": float(R["score"]), "cv_mean": float(np.mean(R["per"])),
                "cv_std": float(np.std(R["per"], ddof=1)), "holdout_score": None,
                "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)), "test": str(te_path.relative_to(core.ROOT))}})
    rec["config"]["exp_id"] = exp_id
    if spec.get("adv"):
        rec.update(model="submission009 matrix, class multipliers re-fitted on Bay-of-Bengal importance weights "
                   "(adversarial LightGBM, w clipped 0.2-5) + pair smoothing 0.5 + submission009's caps")
    if spec.get("ovr"):
        rec.update(model="submission009 matrix + one-vs-rest rare-class specialists (V7 + within-sea ranks, Platt "
                   "inside the folds) + class weights + pair smoothing 0.5 + submission009's caps")
    if spec.get("stack"):
        rec.update(model=f"per-class L2 meta-stacker (rho {spec['stack']['rho']}) + class weights + pair smoothing "
                   "0.5 + submission009's test-only caps")
    if spec.get("em"):
        rec.update(model="EM label shift (damped MAP-EM, ratio clip 1/4-4) + pair smoothing 0.5 + expected macro-F1 "
                   "decisions (class shares 0.3-15%) on submission009's raw blend", pairsmooth_lam=spec["lam"])
    if "cap" in spec:                                 # submission008 designs: smoothing before the test-only cap
        rec.update(model=f"xwt nested blend + class weights + pair smoothing (lam {spec['lam']}, before the cap) + "
                   "test-only band cap", pairsmooth_lam=spec["lam"], test_cap=spec["cap"],
                   test_max_class=spec["max_class"])
    core.append_jsonl(run_cv.REGISTRY, rec)
    record_decision(exp_id, "KEPT", reason, "round2")
    from src.submission.make import build
    path = build(exp_id, note)
    sid, lab = labels_in_sample_order(R)
    sub = pd.read_csv(path, dtype=str)
    same = int((sub.label.to_numpy() == lab).sum())
    print(f"WRITTEN|{path.relative_to(core.ROOT)}|labels equal to the in-memory decision: {same}/{len(lab)}")


def compare(name, n_boot=2000):
    """Candidate vs submission003 / submission004: paired bootstrap of the nested OOF gain over ships, per-class OOF
    F1, test class shares and test-label agreement (aggregates only; submission files are only read)."""
    from src.ensemble.nested_blend_cw import load
    R = X.summarise(evaluate(name))
    D = X._data()
    cl = np.array([str(c) for c in D["classes"]])
    ids, y = D["ids"].astype(str), D["y"]
    oof = {"cand": R["pred"]}
    _, o, _ = load(X.SUB4)            # register_multi stored submission004's NESTED adjusted probabilities
    pc = [c for c in o.columns if c.startswith("p_")]
    oof["sub4"] = o.set_index(o["id"].astype(str)).loc[ids, pc].to_numpy().argmax(1)
    # submission003's record points at member e001's raw OOF, so re-derive its nested predictions (e001 + e012, alpha
    # grid 0..1 step 0.1 + class weights; simplex(2) is the same ordered grid) and check the registered score
    X.DESIGNS["sub3_self"] = dict(fam=[["e001"], ["e012"]], step=0.1, rules=False)
    R3 = X.evaluate("sub3_self", workers=1)
    s3, f3 = X._ref(X.SUB3)
    if abs(R3["score"] - s3) > 1e-12 or np.abs(R3["per"] - f3).max() > 1e-12:
        raise SystemExit(f"submission003 nested re-derivation mismatch: {R3['score']} vs {s3}")
    oof["sub3"] = R3["pred"]
    print(f"submission003 nested predictions re-derived exactly ({R3['score']:.6f})")
    rng = np.random.default_rng(0)
    boot = {"sub4": [], "sub3": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        for tag in boot:
            boot[tag].append(fast_f1(y[i], oof["cand"][i], 18) - fast_f1(y[i], oof[tag][i], 18))
    out = {"design": name, "nested": R["score"], "bootstrap": {}}
    for tag, d in boot.items():
        d = np.array(d)
        out["bootstrap"][tag] = {"mean": float(d.mean()), "p_gain": float((d > 0).mean()),
                                 "ci90": [float(np.quantile(d, .05)), float(np.quantile(d, .95))]}
        print(f"BOOT|vs {tag}: mean {d.mean():+.4f}, P(gain > 0) {(d > 0).mean():.3f}, 90% CI "
              f"[{np.quantile(d, .05):+.4f}, {np.quantile(d, .95):+.4f}]")
    def f1c(p):
        cm = np.bincount(y * 18 + p, minlength=324).reshape(18, 18)
        tp = np.diag(cm).astype(float)
        den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
        return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    sid, lab = labels_in_sample_order(R)
    subs = {"cand": lab}
    for tag, f in (("sub3", "submission003.csv"), ("sub4", "submission004.csv"), ("sub5", "submission005.csv")):
        s = pd.read_csv(core.ROOT / "submissions/round2" / f, dtype=str)
        assert (s.id.to_numpy() == sid).all()
        subs[tag] = s.label.to_numpy()
    for tag, p in (("tab3_cand", X.WT_SHIFT / "submissions/round2/cand_shift_best.csv"),
                   ("tab2_cand", X.WT_TAB / "submissions/round2/cand_tab_best.csv")):
        if p.exists():
            s = pd.read_csv(p, dtype=str)
            if (s.id.to_numpy() == sid).all():
                subs[tag] = s.label.to_numpy()
    prior = pd.Series(cl[y]).value_counts(normalize=True) * 100
    tab = pd.DataFrame({"AS_train%": prior})
    for tag, v in subs.items():
        tab[f"{tag}%"] = pd.Series(v).value_counts(normalize=True) * 100
    tab["oofF1_cand"], tab["oofF1_sub4"] = pd.Series(f1c(oof["cand"]), cl), pd.Series(f1c(oof["sub4"]), cl)
    tab = tab.fillna(0).sort_values("cand%", ascending=False)
    print(tab.round(2).to_string())
    agree = {tag: float((v == lab).mean()) for tag, v in subs.items() if tag != "cand"}
    print("AGREE|test labels identical to: " + ", ".join(f"{k} {v * 100:.1f}%" for k, v in agree.items()))
    out.update(agreement=agree, table=tab.round(4).to_dict())
    (X.OUT / f"compare_{name}.json").write_text(json.dumps(out, indent=1, default=float))


def pick(exp_id, cands, report, note):
    """Score the candidate and report-only designs; write the highest-nested candidate that passes its gate."""
    res = {}
    for n in cands + report:
        R = X.summarise(evaluate(n))
        res[n] = (R["score"], R["pass"], R)
    ok = [n for n in cands if res[n][1]]
    if not ok:
        record_decision(exp_id, "KILLED", "no candidate passed: " + "; ".join(
            f"{n} nested {res[n][0]:.4f}" for n in cands), "round2")
        print("PICK|none passed: nothing written", flush=True)
        return None
    best = max(ok, key=lambda n: (res[n][0], -cands.index(n)))
    R = res[best][2]
    full = (f"{note} {best}: nested {R['score']:.4f} ({R['d4']:+.4f} vs submission004, {R['better4']}/5 folds), "
            f"research {R['research']:.1f}%, max {R['max_class']} {R['max_share']:.1f}%")
    print(f"PICK|{best}|nested {R['score']:.4f}", flush=True)
    write(best, exp_id, full)
    return best


def repro(name, csv):
    R = evaluate(name)
    sid, lab = labels_in_sample_order(R)
    sub = pd.read_csv(core.ROOT / csv, dtype=str)
    same = int((sub.label.to_numpy() == lab).sum()) if (sub.id.to_numpy() == sid).all() else -1
    print(f"REPRO|{name}|{csv}|{same}/{len(lab)} labels identical|{'PASS' if same == len(lab) else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "compare", "write", "repro", "pick"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--note", default="")
    ap.add_argument("--report", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "score":
        for n in a.args:
            X.summarise(evaluate(n))
    elif a.cmd == "compare":
        compare(a.args[0])
    elif a.cmd == "pick":                             # pick <exp_id> <candidate designs...> --report <designs...>
        pick(a.args[0], a.args[1:], a.report, a.note)
    elif a.cmd == "write":
        write(a.args[0], a.args[1], a.note)
    else:
        repro(a.args[0], a.args[1])


if __name__ == "__main__":
    main()
