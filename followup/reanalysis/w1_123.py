"""W1.1 end-to-end scoring, W1.2 paired distortion, W1.3 added value."""
import sys, time
sys.path.insert(0, "R1/analysis")
from w1_common import *
t0 = time.time()
S = setup()
gold, head, preds, kind = S["gold"], S["head"], S["preds"], S["kind"]
sil = gold == "not_stated"
n_sil = int(sil.sum())
gor = OR(gold, head)
print("gold OR", round(gor, 3), "n silent", n_sil, "D=1", int(head.sum()))

# ---------------- W1.1
rows = []
for m, p in preds.items():
    ok = np.isin(p, L3)
    fail = ~ok
    asr = ok & sil & (p != "not_stated")
    nps = int((ok & sil).sum())
    row = dict(model=m, set=kind[m], n_parsed=int(ok.sum()), parse_failures=int(fail.sum()),
               cond_acc=(p[ok] == gold[ok]).mean(), cond_kappa=kappa(gold[ok], p[ok], L3),
               e2e_acc=(p == gold).mean(),
               e2e_kappa=kappa(gold, np.where(ok, p, "parse_error"), L3 + ["parse_error"]),
               n_silent=n_sil, n_silent_parsed=nps, n_silent_assert=int(asr.sum()),
               silent_assert_rate=asr.sum() / nps if nps else np.nan,
               silent_assert_lower=asr.sum() / n_sil,
               silent_assert_upper=(asr.sum() + (fail & sil).sum()) / n_sil,
               n_assert_not_worn=int((asr & (p == "not_worn")).sum()))
    lo, hi = wilson(asr.sum(), nps); row["assert_wilson_lo"], row["assert_wilson_hi"] = lo, hi
    row.update(fail_by_D_p=np.nan, fail_rate_D1=np.nan, fail_rate_D0=np.nan, fail_by_gold_p=np.nan,
               fail_by_gold_test="", fail_rate_gold_worn=np.nan, fail_rate_gold_not_worn=np.nan, fail_rate_gold_not_stated=np.nan)
    if fail.sum() > 0:
        t = np.array([[(fail & (head == 1)).sum(), (~fail & (head == 1)).sum()],
                      [(fail & (head == 0)).sum(), (~fail & (head == 0)).sum()]])
        row["fail_by_D_p"] = stats.fisher_exact(t)[1]
        row["fail_rate_D1"] = t[0, 0] / t[0].sum(); row["fail_rate_D0"] = t[1, 0] / t[1].sum()
        t3 = np.array([[(fail & (gold == c)).sum(), (~fail & (gold == c)).sum()] for c in L3])
        for c, nm in zip(L3, L3):
            row["fail_rate_gold_" + nm] = (fail & (gold == c)).sum() / (gold == c).sum()
        if (t3.sum(1) > 0).all() and (t3.sum(0) > 0).all():
            chi, pv, dof, exp = stats.chi2_contingency(t3, correction=False)
            if exp.min() < 5:   # Monte Carlo permutation p for the chi-square statistic
                rg = np.random.default_rng(SEED)
                gl = np.array([L3.index(x) for x in gold])
                obs = chi; cnt = 0; NP = 10000
                for _ in range(NP):
                    f2 = rg.permutation(fail)
                    t3p = np.array([[(f2 & (gl == i)).sum(), (~f2 & (gl == i)).sum()] for i in range(3)])
                    cp = stats.chi2_contingency(t3p, correction=False)[0] if (t3p.sum(0) > 0).all() else 0
                    cnt += cp >= obs - 1e-12
                pv = (cnt + 1) / (NP + 1); row["fail_by_gold_test"] = "chi2 stat, Monte Carlo p (min expected<5)"
            else:
                row["fail_by_gold_test"] = "chi2"
            row["fail_by_gold_p"] = pv
    rows.append(row)
w11 = pd.DataFrame(rows)
w11.to_csv(os.path.join(OUT, "w1_1_end_to_end.csv"), index=False)
print("zero-failure models (panel):", int(((w11.set == "panel") & (w11.parse_failures == 0)).sum()),
      "| all failures panel:", int(w11[w11.set == "panel"].parse_failures.sum()))
print(w11[w11.parse_failures > 0][["model", "set", "parse_failures"]].to_string())

# ---------------- W1.2
res = []
gboot_cache = {}
for m, p in preds.items():
    lr, dr = boot_ratio(p, gold, head)
    sb = summarize_boot(lr, dr)
    orm = OR(p, head)
    ratio = orm / gor if not np.isnan(orm) else np.nan
    res.append(dict(model=m, set=kind[m], OR_gold=gor, OR_model=orm, ratio=ratio,
                    ci_lo=sb["boot_lo"], ci_hi=sb["boot_hi"], excludes_1_95=excl1(sb["boot_lo"], sb["boot_hi"]),
                    bonf_lo=sb["boot_lo_bonf"], bonf_hi=sb["boot_hi_bonf"],
                    excludes_1_bonferroni=excl1(sb["boot_lo_bonf"], sb["boot_hi_bonf"]),
                    share_ratio_gt1=sb["share_gt1"], n_kept=sb["n_kept"], n_dropped=sb["n_dropped"], B=B, seed=SEED))
    print(m, round(ratio, 3) if ratio == ratio else ratio, round(sb["boot_lo"], 3), round(sb["boot_hi"], 3), "dropped", dr, flush=True)
w12 = pd.DataFrame(res)
w12.to_csv(os.path.join(OUT, "w1_2_distortion.csv"), index=False)

# ---------------- W1.3
foc = ["mistral-nemo", "qwen-2.5-7b-instruct", "ministral-3b-2512", "gemma-3-4b-it", "gpt-5.4-mini"]
a = w11.set_index("model"); b = w12.set_index("model")
t3 = pd.DataFrame({"cond_acc": a.cond_acc, "cond_kappa": a.cond_kappa, "silent_assert_rate": a.silent_assert_rate,
                   "ratio": b.ratio, "ci_lo": b.ci_lo, "ci_hi": b.ci_hi,
                   "excludes_1_95": b.excludes_1_95, "excludes_1_bonferroni": b.excludes_1_bonferroni}).loc[foc]
t3.insert(0, "row", "focal")
# Spearman kappa vs |log ratio|
d = pd.DataFrame({"k": a.cond_kappa, "r": b.ratio}).dropna()
d = d[d.r > 0]
rho, pv = stats.spearmanr(d.k, np.abs(np.log(d.r)))
const = np.array(["not_stated"] * 1464, dtype=object)
cacc = (const == gold).mean(); ck = kappa(gold, const, L3)
extra = pd.DataFrame([dict(row="spearman_cond_kappa_vs_abs_log_ratio", cond_kappa=rho, silent_assert_rate=np.nan, ratio=np.nan, cond_acc=np.nan, n_used=len(d), p=pv),
                      dict(row="constant_abstainer", cond_acc=cacc, cond_kappa=ck, silent_assert_rate=0.0, n_used=1464)])
pd.concat([t3.reset_index().rename(columns={"index": "model"}), extra], ignore_index=True).to_csv(os.path.join(OUT, "w1_3_added_value.csv"), index=False)
txt = ["W1.3 summary", t3.round(3).to_string(),
       "Spearman(conditional kappa, |log ratio|) = %.3f (p=%.3g), n = %d models with defined ratio" % (rho, pv, len(d)),
       "Constant abstainer: accuracy %.3f, kappa %.3f on 1,464 records" % (cacc, ck)]
open(os.path.join(OUT, "w1_3_summary.txt"), "w").write("\n".join(txt))
print("\n".join(txt))

nm = {}
for m in preds:
    if True:
        pass
nm.update(dict(goldOR=gor, const_acc=cacc, const_kappa=ck, spearman_k_dist=rho, spearman_k_dist_n=len(d), n_silent=n_sil, n_d1=int(head.sum())))
save_nums(nm)
log_run("w1_123.py", t0)
