"""Shared helpers for the W1 analysis. Run scripts from ROOT (project root)."""
import json, math, os, time, importlib.util
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.getcwd()
NEISS = os.path.dirname(ROOT)
OUT = os.path.join(ROOT, "R1", "analysis", "out")
os.makedirs(OUT, exist_ok=True)
SEED = 20261209
B = 10000
L3 = ["worn", "not_worn", "not_stated"]
NM = {"helmet_worn": "worn", "helmet_not_worn": "not_worn", "helmet_unreported": "not_stated"}
BONF_ALPHA = 0.05 / 33
NUMS = os.path.join(OUT, "_numbers.json")


def short(m):
    return m.split("/")[1]


def load_panel():
    r = pd.read_csv(os.path.join(ROOT, "results/llm_bench/raw.csv"))
    r["m"] = r.model.map(short)
    s = pd.read_csv(os.path.join(ROOT, "results/llm_bench/sweep.csv"))
    s["m"] = s.model.map(short)
    return r, s


def load_gold():
    g = pd.read_csv(os.path.join(ROOT, "release/data/helmet_gold_1500.csv"))
    return g


def setup():
    """Return dict with ids, gold, head, per-model aligned predictions for all 33 models."""
    r, s = load_panel()
    g = load_gold()
    base = r.drop_duplicates("annotation_id").set_index("annotation_id")[["gold", "head", "sev"]]
    ids = base.index.values
    gold = base["gold"].to_numpy().astype(object)
    head = base["head"].to_numpy()
    assert len(ids) == 1464
    preds, kind = {}, {}
    for df, k in ((r, "panel"), (s, "sweep")):
        for m, d in df.groupby("m"):
            assert d.annotation_id.is_unique and len(d) == 1464, m
            dd = d.set_index("annotation_id").reindex(ids)
            assert (dd.gold.to_numpy() == gold).all() and (dd["head"].to_numpy() == head).all()
            assert m not in preds
            preds[m] = dd.pred.to_numpy().astype(object)
            kind[m] = k
    gi = g.set_index("annotation_id").loc[ids]
    # consistency of gold labels with gold file
    assert (gi.gold_helmet_label.map(NM).to_numpy() == gold).all()
    sweepinfo = s.drop_duplicates("m").set_index("m")[["params_B", "generation", "model"]]
    return dict(ids=ids, gold=gold, head=head, preds=preds, kind=kind, gi=gi, g=g,
                sweepinfo=sweepinfo, raw=r, sweep=s)


def kappa(a, b, labs):
    a = np.asarray(a, dtype=object); b = np.asarray(b, dtype=object)
    if len(a) == 0:
        return np.nan
    po = (a == b).mean()
    pe = sum((a == l).mean() * (b == l).mean() for l in labs)
    if pe >= 1:
        return np.nan
    return (po - pe) / (1 - pe)


def OR(lab, head, w=None):
    lab = np.asarray(lab, dtype=object); head = np.asarray(head)
    if w is None:
        w = np.ones(len(lab))
    A = ((lab == "worn") & (head == 1)); Bc = ((lab == "worn") & (head == 0))
    C = ((lab == "not_worn") & (head == 1)); D = ((lab == "not_worn") & (head == 0))
    a, b, c, d = (w[A].sum(), w[Bc].sum(), w[C].sum(), w[D].sum())
    if min(a, b, c, d) == 0:
        return np.nan
    return (a * d) / (b * c)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (cen - hw, cen + hw)


def clopper(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (lo, hi)


def cells(lab, head):
    lab = np.asarray(lab, dtype=object)
    return [((lab == "worn") & (head == 1)), ((lab == "worn") & (head == 0)),
            ((lab == "not_worn") & (head == 1)), ((lab == "not_worn") & (head == 0))]


def boot_ratio(pred, gold, head, nboot=B, seed=SEED, chunk=500):
    """Paired bootstrap of OR(pred)/OR(gold). Fresh generator per call.
    Returns dict: kept log-ratios array, dropped count."""
    n = len(gold)
    rng = np.random.default_rng(seed)
    pc = np.stack(cells(pred, head)).astype(np.int32)   # 4 x n
    gc = np.stack(cells(gold, head)).astype(np.int32)
    out = []
    dropped = 0
    done = 0
    while done < nboot:
        k = min(chunk, nboot - done)
        idx = rng.integers(0, n, size=(k, n))
        ps = np.stack([pc[j][idx].sum(1) for j in range(4)]).astype(float)
        gs = np.stack([gc[j][idx].sum(1) for j in range(4)]).astype(float)
        ok = (ps.min(0) > 0) & (gs.min(0) > 0)
        dropped += int((~ok).sum())
        lp = np.log(ps[0] * ps[3]) - np.log(ps[1] * ps[2])
        lg = np.log(gs[0] * gs[3]) - np.log(gs[1] * gs[2])
        out.append((lp - lg)[ok])
        done += k
    return np.concatenate(out), dropped


def summarize_boot(lr, dropped, nboot=B):
    if len(lr) == 0:
        return dict(boot_lo=np.nan, boot_hi=np.nan, boot_lo_bonf=np.nan, boot_hi_bonf=np.nan,
                    share_gt1=np.nan, n_kept=0, n_dropped=dropped)
    lo, hi = np.exp(np.percentile(lr, [2.5, 97.5]))
    qb = 100 * np.array([BONF_ALPHA / 2, 1 - BONF_ALPHA / 2])
    lob, hib = np.exp(np.percentile(lr, qb))
    return dict(boot_lo=lo, boot_hi=hi, boot_lo_bonf=lob, boot_hi_bonf=hib,
                share_gt1=float((lr > 0).mean()), n_kept=len(lr), n_dropped=dropped)


def excl1(lo, hi):
    if np.isnan(lo):
        return np.nan
    return bool(lo > 1 or hi < 1)


def save_nums(d):
    cur = {}
    if os.path.exists(NUMS):
        cur = json.load(open(NUMS))
    cur.update({k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in d.items()})
    json.dump(cur, open(NUMS, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def log_run(script, t0):
    p = os.path.join(OUT, "RUN_LOG.md")
    import sys
    if not os.path.exists(p):
        open(p, "w").write("# W1 run log\n\nInterpreter: `%s`\n\n| script | run time (s) | finished |\n|---|---|---|\n" % sys.executable)
    open(p, "a").write("| %s | %.1f | %s |\n" % (script, time.time() - t0, time.strftime("%Y-%m-%d %H:%M:%S")))


def load_prelim_fn():
    path = os.path.join(NEISS, "data_collection/_internal_data_collection/scripts/collect_neiss_bicycle_internal_data.py")
    spec = importlib.util.spec_from_file_location("collect_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
