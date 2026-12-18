"""W1.6 head vs face, W1.7 size association, Extra model-consensus audit."""
import sys, time, ast, re
sys.path.insert(0, "R1/analysis")
from w1_common import *
import statsmodels.api as sm
t0 = time.time()
S = setup()
gold, head, preds, kind, ids = S["gold"], S["head"], S["preds"], S["kind"], S["ids"]
gi = S["gi"]; sil = gold == "not_stated"
bp = gi.Body_Part_cat.to_numpy()
nums = {}

# ---------------------------------------------------------------- W1.6
groups = [("Head", np.isin(bp, ["Head"])), ("Face", np.isin(bp, ["Face"])),
          ("Mouth/Ear/Eyeball", np.isin(bp, ["Mouth", "Ear", "Eyeball"])), ("Neck", np.isin(bp, ["Neck"])),
          ("D=0 (all other)", head == 0)]
rows = []
cond = {}
for m, p in preds.items():
    ok = np.isin(p, L3); asr = ok & sil & (p != "not_stated")
    cond[m] = asr.sum() / (ok & sil).sum()
    if cond[m] <= 0.05:
        continue
    for gn, gm in groups:
        ms = sil & gm; mp = ms & ok; a = asr & gm
        lo, hi = wilson(a.sum(), mp.sum())
        rows.append(dict(model=m, set=kind[m], model_cond_silent_rate=cond[m], group=gn, n_silent=int(ms.sum()), n_silent_parsed=int(mp.sum()),
                         n_asserted=int(a.sum()), rate=a.sum() / mp.sum() if mp.sum() else np.nan, wilson_lo=lo, wilson_hi=hi,
                         n_asserted_not_worn=int((a & (p == "not_worn")).sum())))
w16 = pd.DataFrame(rows); w16.to_csv(os.path.join(OUT, "w1_6_bodypart.csv"), index=False)
print("models with cond rate >5%:", w16.model.nunique())
print(w16[w16.model == "mistral-nemo"].round(3).to_string())
mn = w16[w16.model == "mistral-nemo"].set_index("group")
for gn, key in (("Head", "head"), ("Face", "face"), ("Mouth/Ear/Eyeball", "mouth"), ("Neck", "neck"), ("D=0 (all other)", "other")):
    nums["mn_" + key + "_rate"] = mn.loc[gn, "rate"]; nums["mn_" + key + "_n"] = int(mn.loc[gn, "n_silent"])

# ---------------------------------------------------------------- W1.7
src = open(os.path.join(ROOT, "code/analyze_sweep.py"), encoding="utf-8").read()
def grab(name):
    mt = re.search(name + r"\s*=\s*(\{.*?\})", src, re.S)
    return ast.literal_eval(mt.group(1))
MAIN_SIZE, MAIN_GEN = grab("MAIN_SIZE"), grab("MAIN_GEN")
# Sizes as in Tables 3 and 5 (developer totals, R1/analysis/out/supp/model_sizes_verified.csv). Only models whose size the
# tables give as one count enter: gpt-oss-20b is listed as 21B total / 3.6B active (mixture-of-experts) and is left out,
# like the other mixture-of-experts panel models, which code/analyze_sweep.py already omits.
MAIN_SIZE.pop("openai/gpt-oss-20b")
SWEEP_TOTAL = {"ministral-3b-2512": 4, "ministral-8b-2512": 9}  # 3.4B/8.4B language model + 0.4B vision encoder; "3b"/"8b" are names
r = S["raw"]; modelid = r.drop_duplicates("m").set_index("m").model
rows = []
for full, sz in MAIN_SIZE.items():
    m = short(full); rows.append((m, full, float(sz), MAIN_GEN[full], "panel"))
for m, rw in S["sweepinfo"].iterrows():
    rows.append((m, rw["model"], float(SWEEP_TOTAL.get(m, rw.params_B)), rw.generation, "sweep"))
d = pd.DataFrame(rows, columns=["m", "full", "size", "gen", "set"])
d["family"] = d.full.str.split("/").str[0]
ps = []
for m in d.m:
    p = preds[m]; ok = np.isin(p, L3)
    ps.append(((ok & sil).sum(), (ok & sil & (p != "not_stated")).sum()))
d["n_parsed_silent"] = [x[0] for x in ps]; d["n_assert"] = [x[1] for x in ps]; d["rate"] = d.n_assert / d.n_parsed_silent
d["log10size"] = np.log10(d["size"]); d["current"] = (d.gen == "current").astype(int)
rho, _ = stats.spearmanr(d["size"], d.rate)
rng = np.random.default_rng(SEED)
NP = 20000
rk = lambda v: stats.rankdata(v)
rx_, ry = rk(d["size"].values), rk(d.rate.values)
cnt = 0
for _ in range(NP):
    pr = rng.permutation(ry)
    rp = np.corrcoef(rx_, pr)[0, 1]
    cnt += abs(rp) >= abs(rho) - 1e-12
p_plain = cnt / NP; p_plus = (cnt + 1) / (NP + 1)
nmod, nfam = len(d), d.family.nunique()
print("n models", nmod, "families", nfam, "rho", round(rho, 3), "perm p", p_plain, p_plus)
X = sm.add_constant(d[["log10size", "current"]].astype(float))
y = np.column_stack([d.n_assert, d.n_parsed_silent - d.n_assert])
glm = sm.GLM(y, X, family=sm.families.Binomial())
f0 = glm.fit()                      # binomial MLE (coefficients are identical under quasi-binomial)
fc = glm.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.family)[0]})
disp = f0.pearson_chi2 / f0.df_resid   # quasi-binomial dispersion, computed explicitly (statsmodels scale="X2" mis-scales two-column endog)
class _Q: pass
fq = _Q(); fq.params = f0.params; fq.bse = f0.bse * np.sqrt(disp); fq.df_resid = f0.df_resid
out7 = []
for i, nm_ in enumerate(X.columns):
    tq = fq.params.iloc[i] / fq.bse.iloc[i]
    out7.append(dict(term=nm_, coef=fq.params.iloc[i], se_quasibinomial=fq.bse.iloc[i], p_quasi_t=2 * stats.t.sf(abs(tq), fq.df_resid),
                     se_cluster_robust=fc.bse.iloc[i], p_cluster_z=fc.pvalues.iloc[i], se_binomial_naive=f0.bse.iloc[i],
                     dispersion=disp, df_resid=fq.df_resid, n_models=nmod, n_families=nfam))
out7.append(dict(term="spearman_size_vs_rate", coef=rho, p_quasi_t=p_plus, n_models=nmod, n_families=nfam,
                 se_quasibinomial=np.nan, dispersion=np.nan, df_resid=np.nan, se_cluster_robust=np.nan,
                 p_cluster_z=p_plain))
w17 = pd.DataFrame(out7); w17.to_csv(os.path.join(OUT, "w1_7_size.csv"), index=False)
d.to_csv(os.path.join(OUT, "w1_7_size_models.csv"), index=False)
txt = ["W1.7 size association (no threshold estimated)", "models=%d families=%d (%s)" % (nmod, nfam, ", ".join(sorted(d.family.unique()))),
       "Spearman rho(size, conditional silent-stratum assertion rate) = %.3f; permutation p (20,000, seed %d) = %.4f (plain proportion), %.4f ((k+1)/(N+1))" % (rho, SEED, p_plain, p_plus),
       w17.round(4).to_string(), "Cluster-robust SEs from %d clusters are unreliable at this cluster count; quasi-binomial dispersion %.2f." % (nfam, disp)]
open(os.path.join(OUT, "w1_7_summary.txt"), "w").write("\n".join(txt))
print("\n".join(txt))
nums.update(size_rho=rho, size_p=p_plus, size_p_plain=p_plain, size_n=nmod, size_fam=nfam,
            size_b=fq.params["log10size"], size_se=fq.bse["log10size"], size_se_cl=fc.bse["log10size"],
            cur_b=fq.params["current"], cur_se=fq.bse["current"], cur_se_cl=fc.bse["current"], size_disp=disp)

# ---------------------------------------------------------------- Extra
allm = [m for m in preds if kind[m] == "panel"]
capable = [m for m in allm if m not in ("mistral-nemo", "llama-3.2-3b-instruct", "llama-3.2-1b-instruct")]
assert len(allm) == 21 and len(capable) == 18
src_ = gi.gold_helmet_label_source.to_numpy()
dbl = np.isin(src_, ["coder_agreement_overlap", "adjudicated_disagreement"]); sgl = src_ == "coder1_main"
rowsx = []; kd = []; ks = []
for m in capable:
    p = preds[m]; ok = np.isin(p, L3)
    a = ok & dbl; b = ok & sgl
    k1 = kappa(gold[a], p[a], L3); k2 = kappa(gold[b], p[b], L3)
    kd.append(k1); ks.append(k2)
    rowsx.append(dict(section="model", item=m, kappa_double=k1, kappa_single=k2, n_double_parsed=int(a.sum()), n_single_parsed=int(b.sum())))
for nm_, arr in (("double", kd), ("single", ks)):
    rowsx.append(dict(section="summary", item="kappa_%s_min_max_median" % nm_, kappa_double=np.nan, kappa_single=np.nan,
                      value="%.3f | %.3f | %.3f" % (min(arr), max(arr), np.median(arr))))
dis = np.zeros(len(ids), int)
for m in capable:
    p = preds[m]; dis += (np.isin(p, L3) & (p != gold)).astype(int)
for k in (1, 9, 12, 15):
    rowsx.append(dict(section="count", item="records_with_ge_%d_capable_models_disagreeing" % k, value=int((dis >= k).sum())))
rec = pd.DataFrame({"annotation_id": ids, "n_capable_disagree": dis, "gold": gold, "source": src_}).query("n_capable_disagree>=12")
for _, rw in rec.iterrows():
    rowsx.append(dict(section="record_ge12", item=rw.annotation_id, value="%d disagree; gold=%s; source=%s" % (rw.n_capable_disagree, rw.gold, rw.source)))
pd.DataFrame(rowsx).to_csv(os.path.join(OUT, "w1_x_consensus.csv"), index=False)
print("double kappa range %.3f-%.3f median %.3f | single %.3f-%.3f median %.3f" % (min(kd), max(kd), np.median(kd), min(ks), max(ks), np.median(ks)))
print("ge1/9/12/15:", [int((dis >= k).sum()) for k in (1, 9, 12, 15)], "sources of >=12:", rec.source.value_counts().to_dict(), "n>=12", len(rec))
nums.update(kd_min=min(kd), kd_max=max(kd), kd_med=float(np.median(kd)), ks_min=min(ks), ks_max=max(ks), ks_med=float(np.median(ks)),
            dis1=int((dis >= 1).sum()), dis9=int((dis >= 9).sum()), dis12=int((dis >= 12).sum()), dis15=int((dis >= 15).sum()),
            dis12_single=int((rec.source == "coder1_main").sum()))
save_nums(nums)
log_run("w1_67x.py", t0)
