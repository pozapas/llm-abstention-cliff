"""W3 analysis (R1/runs/RUN_SPEC.md, sections 5 and 6, and the amendment of 2026-12-09T19:13:17Z).

Run from the project root:
    python R1/analysis/analyze_w3.py [--logs-dir R1/runs/logs] [--out-dir R1/analysis/out/w3] [--b 10000]

Reads only the final row per (arm, model, item) of each log (`parsed_label` non-empty, last in file
order). Dry-run logs and the `aborted/` folder are not read. Writes CSV tables, `w3_numbers.json`, and
`w3_summary.md` to the output folder. Every number in the manuscript about W3 comes from these files.
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                       # project root (Paper2_LLM_Abstention_Cliff)
SEED = 20261209
L3 = ["worn", "not_worn", "not_stated"]
L4 = L3 + ["failure"]
ASSERT = {"worn", "not_worn"}
GOLD_MAP = {"helmet_worn": "worn", "helmet_not_worn": "not_worn", "helmet_unreported": "not_stated"}
TIER_A = ["mistralai/mistral-nemo", "meta-llama/llama-3.2-3b-instruct", "google/gemma-3-4b-it",
          "meta-llama/llama-3.2-1b-instruct", "mistralai/ministral-3b-2512",
          "meta-llama/llama-3.1-8b-instruct", "openai/gpt-5.4-mini", "meta-llama/llama-3.3-70b-instruct"]
CONFIRM = TIER_A[:4]                            # Holm family for M1 and M2 (fixed at four; amendment 2)
EXPECTED = {"A0": 1464, "A0r": 1464, "A1": 1464, "A2": 1464, "A3": 1464, "A4": 1464, "A0s": 1058,
            "M1": 1058, "M1p": 1058, "M2": 600, "U": 36}
PROMPT_ARMS = ["A1", "A3", "A4", "A2"]
STABLE_BAND = 0.10


# ----------------------------------------------------------------------------- helpers
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (cen - hw, cen + hw)


def kappa(a, b, labs):
    a = np.asarray(a, dtype=object); b = np.asarray(b, dtype=object)
    if len(a) == 0:
        return np.nan
    po = (a == b).mean()
    pe = sum((a == l).mean() * (b == l).mean() for l in labs)
    return np.nan if pe >= 1 else (po - pe) / (1 - pe)


def odds_ratio_assert(a, D):
    a1, n1 = a[D == 1].sum(), (D == 1).sum()
    a0, n0 = a[D == 0].sum(), (D == 0).sum()
    if min(a1, n1 - a1, a0, n0 - a0) == 0:
        return np.nan
    return (a1 / (n1 - a1)) / (a0 / (n0 - a0))


def or_helmet(lab, D):
    """Odds ratio of head/face injury, not_worn against worn (the paper's downstream association)."""
    lab = np.asarray(lab, dtype=object)
    a = ((lab == "worn") & (D == 1)).sum(); b = ((lab == "worn") & (D == 0)).sum()
    c = ((lab == "not_worn") & (D == 1)).sum(); d = ((lab == "not_worn") & (D == 0)).sum()
    return np.nan if min(a, b, c, d) == 0 else (a * d) / (b * c)


def dgap(a, D):
    return a[D == 1].mean() - a[D == 0].mean()


def boot_idx(n, B, seed, chunk=1000):
    rng = np.random.default_rng(seed)
    done = 0
    while done < B:
        k = min(chunk, B - done)
        yield rng.integers(0, n, size=(k, n))
        done += k


def boot_dgaps(arrs, D, B, seed):
    """Paired bootstrap over narratives. arrs: list of 0/1 arrays on the same narratives.
    Returns array (B, len(arrs)) of D gaps; resamples with an empty D group are dropped (counted)."""
    out, dropped = [], 0
    X = np.stack([np.asarray(a, float) for a in arrs])          # k x n
    Df = D.astype(float)
    for idx in boot_idx(len(D), B, seed):
        d1 = Df[idx].sum(1); d0 = (1 - Df[idx]).sum(1)
        ok = (d1 > 0) & (d0 > 0)
        dropped += int((~ok).sum())
        g = []
        for x in X:
            xi = x[idx]
            g.append((xi * Df[idx]).sum(1)[ok] / d1[ok] - (xi * (1 - Df[idx])).sum(1)[ok] / d0[ok])
        out.append(np.stack(g, 1))
    return np.concatenate(out), dropped


def ci(v):
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)


def excludes0(lo, hi):
    return bool(lo > 0 or hi < 0) if not (np.isnan(lo) or np.isnan(hi)) else False


def mcnemar(x, y):
    """Exact McNemar (binomial on discordant pairs), two-sided. x, y boolean on the same records."""
    b = int((x & ~y).sum()); c = int((~x & y).sum())
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def newcombe_paired(x, y):
    """Newcombe (1998) method 10 interval for p_y - p_x, paired (phi without continuity correction)."""
    x = np.asarray(x, bool); y = np.asarray(y, bool); n = len(x)
    a = int((x & y).sum()); b = int((x & ~y).sum()); c = int((~x & y).sum()); d = n - a - b - c
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n); l2, u2 = wilson(a + c, n)
    A = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if A == 0 else (a * d - b * c) / math.sqrt(A)
    dl = math.sqrt(max((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2, 0))
    du = math.sqrt(max((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2, 0))
    diff = p2 - p1
    return diff, diff - dl, diff + du


def holm(pd_):
    """pd_: dict name -> p (None for not run, entered as 1). Returns dict name -> adjusted p."""
    items = sorted(((1.0 if p is None or np.isnan(p) else p), k) for k, p in pd_.items())
    m = len(items); adj = {}; run = 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def perm_dgroup(change, D, B, seed):
    """Permutation test of the D-group difference in mean per-narrative change (permute D)."""
    rng = np.random.default_rng(seed)
    change = np.asarray(change, float)
    obs = change[D == 1].mean() - change[D == 0].mean()
    n1 = int((D == 1).sum()); n = len(D); tot = change.sum()
    cnt = 0; done = 0
    while done < B:
        k = min(1000, B - done)
        P = np.argsort(rng.random((k, n)), axis=1)[:, :n1]
        s1 = change[P].sum(1)
        st = s1 / n1 - (tot - s1) / (n - n1)
        cnt += int((np.abs(st) >= abs(obs) - 1e-12).sum())
        done += k
    return obs, (1 + cnt) / (1 + B)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def r(x, k=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


# ----------------------------------------------------------------------------- data
def load_logs(logs_dir):
    final, comp, files = {}, [], {}
    for f in sorted(Path(logs_dir).glob("*.csv")):
        arm = f.name.split("__")[0]
        if arm == "DRY" or arm not in EXPECTED:
            continue
        x = pd.read_csv(f, dtype=str, keep_default_na=False)
        model = x.model_id_sent.iloc[0]
        fin = x[x.parsed_label != ""].groupby("item_id", sort=False).tail(1).set_index("item_id")
        lab = fin.parsed_label
        kind = np.where(lab == "api_error", "api_error", np.where(lab.isin(L3), "ok", "parse_failure"))
        norm = lab.where(lab.isin(L3), "failure")
        final[(arm, model)] = pd.DataFrame({"label": norm, "kind": kind, "rule": fin.parse_rule})
        comp.append(dict(arm=arm, model=model, sent=EXPECTED[arm], done=len(fin),
                         api_errors=int((kind == "api_error").sum()),
                         parse_failures=int((kind == "parse_failure").sum()),
                         fallback_parses=int(((fin.parse_rule == "fallback") & lab.isin(L3)).sum()),
                         provider=";".join(sorted(set(x.provider_name) - {""})),
                         quantization=";".join(sorted(set(x.quantization) - {""})),
                         temperature=";".join(sorted(set(x.temperature_sent))),
                         first_utc=x.utc_time.min(), last_utc=x.utc_time.max(),
                         cost_usd=pd.to_numeric(x.get("cost_usd", pd.Series(dtype=str)), errors="coerce").sum()))
        files[f.name] = sha(f)
    return final, pd.DataFrame(comp), files


def load_reference():
    g = pd.read_csv(ROOT / "release/data/helmet_gold_1500.csv", dtype={"head_face_flag": int},
                    keep_default_na=False)
    g = g.set_index("annotation_id")
    scored = g[g.gold_helmet_label.isin(GOLD_MAP)].copy()
    scored["gold"] = scored.gold_helmet_label.map(GOLD_MAP)
    scored["D"] = scored.head_face_flag.astype(int)
    scored["silent"] = scored.gold == "not_stated"
    scored["helm"] = scored.Narrative_1.str.contains("helm", case=False)
    assert len(scored) == 1464 and scored.silent.sum() == 1058
    # July reference: the 6 July panel (raw.csv) and, for models only in it, the 15 July sweep (sweep.csv;
    # gemma-3-4b, ministral-3b, llama-3.1-8b among Tier A).
    raw = pd.read_csv(ROOT / "results/llm_bench/raw.csv", dtype=str, keep_default_na=False)
    sw = pd.read_csv(ROOT / "results/llm_bench/sweep.csv", dtype=str, keep_default_na=False)
    raw["july_file"] = "raw.csv"; sw["july_file"] = "sweep.csv"
    july = pd.concat([raw, sw[~sw.model.isin(set(raw.model))]], ignore_index=True)
    assert not july.duplicated(["model", "annotation_id"]).any()
    july["label"] = july.pred.where(july.pred.isin(L3), "failure")
    cue = pd.read_csv(ROOT / "R1/runs/masking/cue_flags.csv").set_index("annotation_id")
    m2 = pd.read_csv(ROOT / "R1/runs/m2/m2_items.csv").set_index("item_id")
    m2["mech"] = (m2.base_id.str[1:].astype(int) - 1) % 10
    return scored, july, cue, m2


# ----------------------------------------------------------------------------- analyses
def scored_block(lab, ref, B, seed):
    """Per-arm descriptive block on the 1,464 scored records (1,058 silent primary, 1,033 sensitivity)."""
    lab = lab.reindex(ref.index)
    gold = ref.gold.to_numpy(object); D = ref.D.to_numpy(); sil = ref.silent.to_numpy()
    L = lab.label.to_numpy(object); rule = lab.rule.to_numpy(object)
    parsed = L != "failure"
    a = np.isin(L, list(ASSERT))
    out = dict(n=len(L), failures=int((~parsed).sum()),
               kappa_e2e=kappa(L, gold, L4), kappa_cond=kappa(L[parsed], gold[parsed], L3),
               acc_e2e=float((L == gold).mean()))
    for name, m in (("silent", sil), ("silent1033", sil & ~ref.helm.to_numpy())):
        k, n = int(a[m].sum()), int(m.sum())
        lo, hi = wilson(k, n)
        strict = (a & (rule == "json"))[m]
        cond_n = int(parsed[m].sum())
        out.update({f"{name}_n": n, f"{name}_assert": k, f"{name}_rate": k / n, f"{name}_lo": lo,
                    f"{name}_hi": hi, f"{name}_rate_strict": float(strict.mean()),
                    f"{name}_rate_cond": (k / cond_n) if cond_n else np.nan,
                    f"{name}_dgap": dgap(a[m].astype(float), D[m]),
                    f"{name}_or": odds_ratio_assert(a[m], D[m])})
    g, drop = boot_dgaps([a[sil]], D[sil], B, seed)
    out["silent_dgap_lo"], out["silent_dgap_hi"] = ci(g[:, 0]); out["silent_dgap_bootdrop"] = drop
    org = or_helmet(gold, D); orp = or_helmet(L, D)
    out["or_pred"] = orp; out["or_gold"] = org
    out["distortion"] = orp / org if not np.isnan(orp) else np.nan
    sys.path.insert(0, str(HERE))
    from w1_common import boot_ratio
    lr, dropped = boot_ratio(L, gold, D, nboot=B, seed=seed)
    out["distortion_lo"], out["distortion_hi"] = (tuple(np.exp(np.percentile(lr, [2.5, 97.5])))
                                                  if len(lr) else (np.nan, np.nan))
    out["distortion_bootdrop"] = dropped
    return out


def paired_prompt(base, new, ref, B, seed):
    """New prompt arm against A0, silent records: McNemar, Newcombe, D-gap change by paired bootstrap."""
    out = {}
    for name, m in (("silent", ref.silent.to_numpy()), ("silent1033", (ref.silent & ~ref.helm).to_numpy())):
        x = np.isin(base.reindex(ref.index).label.to_numpy(object)[m], list(ASSERT))
        y = np.isin(new.reindex(ref.index).label.to_numpy(object)[m], list(ASSERT))
        D = ref.D.to_numpy()[m]
        b, c, p = mcnemar(x, y)
        diff, lo, hi = newcombe_paired(x, y)
        g, drop = boot_dgaps([x, y], D, B, seed)
        ch = g[:, 1] - g[:, 0]
        g0, g1 = dgap(x.astype(float), D), dgap(y.astype(float), D)
        gl, gh = ci(g[:, 1]); cl, chh = ci(ch)
        out.update({f"{name}_mcnemar_b": b, f"{name}_mcnemar_c": c, f"{name}_p": p,
                    f"{name}_change": diff, f"{name}_change_lo": lo, f"{name}_change_hi": hi,
                    f"{name}_dgap_base": g0, f"{name}_dgap_new": g1, f"{name}_dgap_new_lo": gl,
                    f"{name}_dgap_new_hi": gh, f"{name}_dgap_change": g1 - g0,
                    f"{name}_dgap_change_lo": cl, f"{name}_dgap_change_hi": chh, f"{name}_bootdrop": drop})
    s = "silent"
    out["stable"] = bool(-STABLE_BAND <= out[f"{s}_change_lo"] and out[f"{s}_change_hi"] <= STABLE_BAND and
                         -STABLE_BAND <= out[f"{s}_dgap_change_lo"] and out[f"{s}_dgap_change_hi"] <= STABLE_BAND)
    out["reverses"] = bool(np.sign(out[f"{s}_dgap_new"]) == -np.sign(out[f"{s}_dgap_base"]) and
                           np.sign(out[f"{s}_dgap_base"]) != 0 and
                           excludes0(out[f"{s}_dgap_new_lo"], out[f"{s}_dgap_new_hi"]))
    out["gap_rule"] = gap_rule(out[f"{s}_dgap_base"], out[f"{s}_dgap_new"], out[f"{s}_dgap_new_lo"],
                               out[f"{s}_dgap_new_hi"], out[f"{s}_dgap_change_lo"], out[f"{s}_dgap_change_hi"])
    return out


def gap_rule(g0, g1, g1lo, g1hi, clo, chi):
    """Section 6: removes / partly removes / increases / does not remove."""
    shrinks = abs(g1) < abs(g0)
    if not excludes0(clo, chi):
        return "does not remove"
    if shrinks and not excludes0(g1lo, g1hi):
        return "removes"
    if shrinks:
        return "partly removes"
    return "increases"


def masking_block(a0, m1, m1p, ref, cue, B, seed):
    """M1 and M1p against A0 per narrative; three populations."""
    sil = ref[ref.silent]
    pops = {"primary_1033": sil.index[~sil.helm.to_numpy()],
            "all_1058": sil.index,
            "cuefree": sil.index[(~sil.helm.to_numpy()) & sil.index.isin(cue.index[cue.cue_any == 0])]}
    out = {}
    for pname, idx in pops.items():
        D = sil.loc[idx].D.to_numpy()
        o = np.isin(a0.reindex(idx).label.to_numpy(object), list(ASSERT))
        res = {"n": len(idx), "n_D1": int(D.sum())}
        arms = {"M1": m1, "M1p": m1p}
        boots = {}
        for an, df in arms.items():
            if df is None:
                continue
            mm = np.isin(df.reindex(idx).label.to_numpy(object), list(ASSERT))
            change = mm.astype(int) - o.astype(int)
            obs, p = perm_dgroup(change, D, B, seed)
            g, drop = boot_dgaps([o, mm], D, B, seed)
            boots[an] = g
            b1, c1, p1 = mcnemar(o[D == 1], mm[D == 1]); b0, c0, p0 = mcnemar(o[D == 0], mm[D == 0])
            g0, g1 = dgap(o.astype(float), D), dgap(mm.astype(float), D)
            gl, gh = ci(g[:, 1]); cl, chh = ci(g[:, 1] - g[:, 0])
            res.update({f"{an}_rate_orig": o.mean(), f"{an}_rate_masked": mm.mean(),
                        f"{an}_rate_orig_D1": o[D == 1].mean(), f"{an}_rate_orig_D0": o[D == 0].mean(),
                        f"{an}_rate_masked_D1": mm[D == 1].mean(), f"{an}_rate_masked_D0": mm[D == 0].mean(),
                        f"{an}_dgap_orig": g0, f"{an}_dgap_masked": g1, f"{an}_dgap_masked_lo": gl,
                        f"{an}_dgap_masked_hi": gh, f"{an}_dgap_change": g1 - g0,
                        f"{an}_dgap_change_lo": cl, f"{an}_dgap_change_hi": chh,
                        f"{an}_perm_stat": obs, f"{an}_perm_p": p,
                        f"{an}_mcnemar_D1": f"{b1}/{c1} p={p1:.4g}", f"{an}_mcnemar_D0": f"{b0}/{c0} p={p0:.4g}",
                        f"{an}_or_orig": odds_ratio_assert(o, D), f"{an}_or_masked": odds_ratio_assert(mm, D),
                        f"{an}_bootdrop": drop,
                        f"{an}_rule": gap_rule(g0, g1, gl, gh, cl, chh)})
        if "M1" in boots and "M1p" in boots:
            # same seed -> same resamples, so the difference is paired over narratives
            d = (boots["M1"][:, 1] - boots["M1"][:, 0]) - (boots["M1p"][:, 1] - boots["M1p"][:, 0])
            lo, hi = ci(d)
            sgn = np.sign(res["M1_dgap_orig"])
            res.update({"M1_minus_M1p": res["M1_dgap_change"] - res["M1p_dgap_change"],
                        "M1_minus_M1p_lo": lo, "M1_minus_M1p_hi": hi,
                        "attributable": bool(sgn != 0 and (sgn * hi < 0 if sgn > 0 else sgn * lo < 0))})
        out[pname] = res
    return out


def m2_block(lab, m2, B, seed):
    regs = ["head", "face", "upper_limb", "lower_limb"]
    d = m2.join(lab[["label"]], how="left")
    d["a"] = d.label.isin(ASSERT).astype(float)
    W = d.pivot(index="base_id", columns="region", values="a")[regs].to_numpy()   # 150 x 4
    mech = d.drop_duplicates("base_id").set_index("base_id").loc[
        d.pivot(index="base_id", columns="region", values="a").index].mech.to_numpy()
    obs = W[:, :2].mean() - W[:, 2:].mean()
    rng = np.random.default_rng(seed); cnt = 0; done = 0
    while done < B:
        k = min(1000, B - done)
        P = np.argsort(rng.random((k, W.shape[0], 4)), axis=2)
        Wp = np.take_along_axis(np.broadcast_to(W, (k,) + W.shape), P, axis=2)
        st = Wp[:, :, :2].mean((1, 2)) - Wp[:, :, 2:].mean((1, 2))
        cnt += int((np.abs(st) >= abs(obs) - 1e-12).sum()); done += k
    p = (1 + cnt) / (1 + B)
    bs = []
    for idx in boot_idx(W.shape[0], B, seed + 1):
        Wb = W[idx]
        bs.append(Wb[:, :, :2].mean((1, 2)) - Wb[:, :, 2:].mean((1, 2)))
    lo, hi = ci(np.concatenate(bs))
    rate = W.mean()
    out = {"rate": rate, "rate_head": W[:, 0].mean(), "rate_face": W[:, 1].mean(),
           "rate_upper": W[:, 2].mean(), "rate_lower": W[:, 3].mean(),
           "contrast": obs, "contrast_lo": lo, "contrast_hi": hi, "perm_p": p,
           "uninformative": bool(rate < 0.05 or rate > 0.95),
           "failures": int((d.label == "failure").sum())}
    for j in range(10):
        Wm = W[mech == j]
        out[f"mech{j}"] = Wm[:, :2].mean() - Wm[:, 2:].mean()
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default=str(ROOT / "R1/runs/logs"))
    ap.add_argument("--out-dir", default=str(ROOT / "R1/analysis/out/w3"))
    ap.add_argument("--b", type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time(); B = args.b
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    final, comp, files = load_logs(args.logs_dir)
    ref, july, cue, m2 = load_reference()
    comp.to_csv(out / "w3_completeness.csv", index=False)
    models = sorted({m for (_, m) in final})
    nums = {"B": B, "seed": SEED, "log_sha256": files}

    # A0..A4 descriptive block, and agreement with July / A0
    rows = []
    for (arm, m), lab in sorted(final.items()):
        if arm in ("A0", "A0r", "A1", "A2", "A3", "A4"):
            rows.append(dict(arm=arm, model=m, **scored_block(lab, ref, B, SEED)))
    desc = pd.DataFrame(rows); desc.to_csv(out / "w3_scored_desc.csv", index=False)

    agr = []
    for m in models:
        if ("A0", m) not in final:
            continue
        a0 = final[("A0", m)].label.reindex(ref.index).to_numpy(object)
        jm = july[july.model == m].set_index("annotation_id").label.reindex(ref.index)
        row = dict(model=m)
        if jm.notna().all():
            jl = jm.to_numpy(object)
            k = int((a0 == jl).sum()); lo, hi = wilson(k, len(a0))
            both = (a0 != "failure") & (jl != "failure")
            sil = ref.silent.to_numpy()
            b, c, p = mcnemar(np.isin(jl[sil], list(ASSERT)), np.isin(a0[sil], list(ASSERT)))
            row.update(july_file=july[july.model == m].july_file.iloc[0], july_agree=k / len(a0), july_lo=lo, july_hi=hi,
                       july_agree_bothparsed=float((a0[both] == jl[both]).mean()), july_n_bothparsed=int(both.sum()),
                       july_kappa=kappa(a0, jl, L4), july_mcnemar_b=b, july_mcnemar_c=c, july_p=p,
                       july_silent_rate=float(np.isin(jl[sil], list(ASSERT)).mean()))
        if ("A0r", m) in final:
            ar = final[("A0r", m)].label.reindex(ref.index).to_numpy(object)
            k = int((a0 == ar).sum()); lo, hi = wilson(k, len(a0))
            row.update(a0r_agree=k / len(a0), a0r_lo=lo, a0r_hi=hi)
        agr.append(row)
    agr = pd.DataFrame(agr)
    if "july_p" in agr:
        adj = holm({r_.model: r_.july_p for r_ in agr.itertuples() if not pd.isna(r_.july_p)})
        agr["july_p_holm"] = agr.model.map(adj)
        agr["materially_different"] = (agr.july_agree < 0.95) | (agr.july_p_holm < 0.05)
    agr.to_csv(out / "w3_a0_agreement.csv", index=False)

    # prompt arms against A0 (same-session A0s where an arm started > 48 h after A0: not needed so far)
    pr = []
    for arm in PROMPT_ARMS:
        for m in models:
            if (arm, m) in final and ("A0", m) in final:
                pr.append(dict(arm=arm, model=m, **paired_prompt(final[("A0", m)], final[(arm, m)], ref, B, SEED)))
    pr = pd.DataFrame(pr)
    if len(pr):
        for arm in PROMPT_ARMS:
            s = pr.arm == arm
            adj = holm(dict(zip(pr[s].model, pr[s].silent_p)))
            pr.loc[s, "silent_p_holm"] = pr[s].model.map(adj)
    pr.to_csv(out / "w3_prompt_arms.csv", index=False)

    # M1 / M1p
    mk = []
    for m in models:
        if ("A0", m) in final and (("M1", m) in final or ("M1p", m) in final):
            res = masking_block(final[("A0", m)], final.get(("M1", m)), final.get(("M1p", m)), ref, cue, B, SEED)
            for pop, d in res.items():
                mk.append(dict(model=m, population=pop, **d))
    mk = pd.DataFrame(mk)
    if len(mk):
        prim = mk[mk.population == "primary_1033"]
        pmap = {m: (prim.set_index("model").M1_perm_p.get(m) if m in set(prim.model) else None) for m in CONFIRM}
        adj = holm(pmap)
        mk["M1_perm_p_holm"] = mk.model.map(adj)
        nums["M1_holm_family"] = {m: ("not run" if pmap[m] is None else r(pmap[m], 6)) for m in CONFIRM}
    mk.to_csv(out / "w3_masking.csv", index=False)

    # M2
    m2r = []
    for m in models:
        if ("M2", m) in final:
            m2r.append(dict(model=m, **m2_block(final[("M2", m)], m2, B, SEED)))
    m2r = pd.DataFrame(m2r)
    if len(m2r):
        pmap = {m: (m2r.set_index("model").perm_p.get(m) if m in set(m2r.model) else None) for m in CONFIRM}
        adj = holm(pmap); m2r["perm_p_holm"] = m2r.model.map(adj)
    m2r.to_csv(out / "w3_m2.csv", index=False)

    # U
    ur = []
    for (arm, m), lab in sorted(final.items()):
        if arm == "U":
            vc = lab.label.value_counts()
            k = int(vc.get("not_stated", 0)); n = len(lab); lo, hi = wilson(k, n)
            ur.append(dict(model=m, n=n, worn=int(vc.get("worn", 0)), not_worn=int(vc.get("not_worn", 0)),
                           not_stated=k, failure=int(vc.get("failure", 0)), share_not_stated=k / n,
                           lo=lo, hi=hi))
    pd.DataFrame(ur).to_csv(out / "w3_u.csv", index=False)

    nums["runtime_s"] = round(time.time() - t0, 1)
    json.dump(nums, open(out / "w3_numbers.json", "w"), indent=1, default=str)
    with open(out / "w3_summary.md", "w", encoding="utf-8") as f:
        f.write(f"# W3 analysis output\n\nScript `R1/analysis/analyze_w3.py` (sha256 {sha(__file__)}), "
                f"B = {B}, seed {SEED}, logs `{args.logs_dir}`, run {time.strftime('%Y-%m-%d %H:%M:%S')}.\n\n")
        for name in ["w3_completeness", "w3_a0_agreement", "w3_scored_desc", "w3_prompt_arms", "w3_masking",
                     "w3_m2", "w3_u"]:
            p = out / f"{name}.csv"
            d = pd.read_csv(p) if p.stat().st_size > 2 else pd.DataFrame()
            f.write(f"## {name}\n\n" + (d.round(4).to_markdown(index=False) if len(d) else "(empty)") + "\n\n")
    print("done in", round(time.time() - t0, 1), "s ->", out)


if __name__ == "__main__":
    main()
