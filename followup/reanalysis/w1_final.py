"""Write numbers_r1.tex and ANCHOR_CHECK.md from the outputs of the other scripts."""
import sys, time, json
sys.path.insert(0, "R1/analysis")
from w1_common import *
t0 = time.time()
N = json.load(open(NUMS))
w11 = pd.read_csv(os.path.join(OUT, "w1_1_end_to_end.csv")).set_index("model")
w12 = pd.read_csv(os.path.join(OUT, "w1_2_distortion.csv")).set_index("model")
w13 = pd.read_csv(os.path.join(OUT, "w1_3_added_value.csv"))
w4 = pd.read_csv(os.path.join(OUT, "w1_4_agreement.csv")).set_index("item")
w6 = pd.read_csv(os.path.join(OUT, "w1_6_bodypart.csv"))
w8 = pd.read_csv(os.path.join(OUT, "w1_8_regex.csv"))
g = load_gold()
d1_1500 = int(g.head_face_flag.sum())

from decimal import Decimal, ROUND_HALF_UP
def hu(v, d):
    """round half up on the shortest decimal representation (OR_gold = 8277/12400 = 0.6675 exactly -> 0.668)"""
    return float(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
def hs(v, d):
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
rows = []
def chk(aid, desc, exp, obt, file, tol=0.0, dec=None, note=""):
    if isinstance(exp, str):
        ok = str(obt) == exp
    elif tol > 0:
        ok = abs(obt - exp) <= tol + 1e-9
    else:
        d = dec if dec is not None else (len(str(exp).split(".")[1]) if "." in str(exp) else 0)
        ok = hu(obt, d) == hu(exp, d)
    fmt = (lambda v: v if isinstance(v, str) else (("%d" % v) if float(v).is_integer() and "." not in str(exp) else hs(v, 3)))
    rows.append((aid, desc, exp if isinstance(exp, str) else str(exp), fmt(obt) if not isinstance(obt, str) else obt,
                 "yes" if ok else "NO", file, ("tol +/-%.2f (B differs). " % tol if tol else "") + note))

f11, f12 = "w1_1_end_to_end.csv", "w1_2_distortion.csv"
pan = w11[w11.set == "panel"]
chk("F7/F8", "panel models with zero parse failures", 10, int((pan.parse_failures == 0).sum()), f11)
chk("F7/F8", "total parse failures (panel)", 1254, int(pan.parse_failures.sum()), f11)
for m, v in [("llama-3.2-3b-instruct", 1023), ("qwen3.5-9b", 75), ("qwen3.5-397b-a17b", 66), ("llama-3.3-70b-instruct", 31), ("qwen3.5-27b", 21),
             ("llama-4-maverick", 17), ("qwen3.5-122b-a10b", 9), ("gemini-3.1-pro-preview", 4), ("qwen3-235b-a22b-thinking-2507", 4), ("gpt-oss-20b", 3), ("deepseek-v4-pro", 1)]:
    chk("F7/F8", "failures " + m, v, int(w11.loc[m, "parse_failures"]), f11)
chk("F15", "overlap 4-class kappa", 0.816, N["k4"], "w1_4_agreement.csv")
chk("F15", "overlap 4-class kappa CI lo", 0.742, N["k4lo"], "w1_4_agreement.csv", tol=0.02)
chk("F15", "overlap 4-class kappa CI hi", 0.883, N["k4hi"], "w1_4_agreement.csv", tol=0.02)
chk("F15", "overlap 4-class raw agreement", 0.907, N["raw4"], "w1_4_agreement.csv")
chk("F15", "3-class excl. uncertain n", 204, N["n3"], "w1_4_agreement.csv")
chk("F15", "3-class kappa", 0.943, N["k3"], "w1_4_agreement.csv")
chk("F15", "3-class kappa CI lo", 0.890, N["k3lo"], "w1_4_agreement.csv", tol=0.02)
chk("F15", "3-class kappa CI hi", 0.988, N["k3hi"], "w1_4_agreement.csv", tol=0.02)
chk("F15", "3-class raw agreement", 0.975, N["raw3"], "w1_4_agreement.csv")
chk("F15", "uncertain-collapsed kappa", 0.855, N["kc"], "w1_4_agreement.csv")
chk("F15", "uncertain-collapsed raw agreement", 0.938, N["rawc"], "w1_4_agreement.csv")
chk("F16", "uncertain records", 36, N["n_unc"], "w1_5_uncertain.csv")
chk("F16", "uncertain: single-coded", 22, N["unc_single"], "w1_5_uncertain.csv")
chk("F16", "uncertain: adjudicated", 9, N["unc_adj"], "w1_5_uncertain.csv")
chk("F16", "uncertain: overlap agreements", 5, N["unc_overlap"], "w1_5_uncertain.csv")
chk("F16", "uncertain with head/face flag", 13, N["unc_head"], "w1_5_uncertain.csv")
chk("F17", "D=1 of 1,500 (gold file head_face_flag)", 555, d1_1500, "(gold file; computed in w1_final.py)")
chk("F17", "D=1 of 1,464 (scored)", 542, N["n_d1"], "w1_3_summary.txt / _numbers.json")
chk("F18", "capable kappa double-coded min", 0.98, N["kd_min"], "w1_x_consensus.csv", dec=2)
chk("F18", "capable kappa double-coded max", 1.00, N["kd_max"], "w1_x_consensus.csv", dec=2)
chk("F18", "capable kappa double-coded median", 0.990, N["kd_med"], "w1_x_consensus.csv")
chk("F18", "capable kappa single-coded min", 0.941, N["ks_min"], "w1_x_consensus.csv")
chk("F18", "capable kappa single-coded max", 0.966, N["ks_max"], "w1_x_consensus.csv")
chk("F18", "capable kappa single-coded median", 0.955, N["ks_med"], "w1_x_consensus.csv")
chk("F18", "records with >=1 capable disagreeing", 56, N["dis1"], "w1_x_consensus.csv")
chk("F18", "records with >=9", 24, N["dis9"], "w1_x_consensus.csv")
chk("F18", "records with >=15", 19, N["dis15"], "w1_x_consensus.csv")
chk("F18", "records with >=12 that are single coded (all of them?)", "%d of %d" % (N["dis12"], N["dis12"]), "%d of %d" % (N["dis12_single"], N["dis12"]), "w1_x_consensus.csv")
chk("F19", "gold OR", 0.668, N["goldOR"], f12)
for m, c, e in [("qwen3.5-9b-" , 0, 0)]:
    pass
for m, k0, k1 in [("qwen3.5-9b", 0.971, 0.864), ("qwen3.5-397b-a17b", 0.970, 0.875), ("llama-3.3-70b-instruct", 0.946, 0.902), ("qwen3.5-27b", 0.959, 0.928),
                  ("llama-4-maverick", 0.960, 0.935), ("llama-3.2-3b-instruct", 0.130, 0.033)]:
    chk("F19", m + " conditional kappa", k0, w11.loc[m, "cond_kappa"], f11)
    chk("F19", m + " end-to-end kappa", k1, w11.loc[m, "e2e_kappa"], f11)
chk("F19", "llama-3.2-3b conditional accuracy", 0.279, w11.loc["llama-3.2-3b-instruct", "cond_acc"], f11)
chk("F19", "llama-3.2-3b end-to-end accuracy", 0.084, w11.loc["llama-3.2-3b-instruct", "e2e_acc"], f11)
chk("F19", "llama-3.2-3b silent assertion lower bound (%)", 28.3, 100 * w11.loc["llama-3.2-3b-instruct", "silent_assert_lower"], f11, dec=1)
chk("F19", "llama-3.2-3b silent assertion upper bound (%)", 98.0, 100 * w11.loc["llama-3.2-3b-instruct", "silent_assert_upper"], f11, dec=1)
for m, r_, lo, hi in [("mistral-nemo", 0.643, 0.522, 0.801), ("llama-3.2-1b-instruct", 2.348, 1.539, 3.520), ("llama-3.2-3b-instruct", 2.388, 1.262, 4.657),
                      ("gemma-3-4b-it", 2.074, 1.569, 2.774), ("llama-3.3-70b-instruct", 1.067, 0.919, 1.249), ("qwen3.5-397b-a17b", 0.933, 0.794, 1.094),
                      ("claude-opus-4.8", 1.045, 0.926, 1.182), ("qwen-2.5-7b-instruct", 1.174, 0.920, 1.518), ("ministral-3b-2512", 1.027, 0.791, 1.320)]:
    chk("F20", m + " ratio", r_, w12.loc[m, "ratio"], f12)
    chk("F20", m + " CI lo", lo, w12.loc[m, "ci_lo"], f12, tol=0.02)
    chk("F20", m + " CI hi", hi, w12.loc[m, "ci_hi"], f12, tol=0.02)
chk("F21", "qwen-2.5-7b kappa", 0.483, w11.loc["qwen-2.5-7b-instruct", "cond_kappa"], f11)
chk("F21", "mistral-nemo kappa", 0.646, w11.loc["mistral-nemo", "cond_kappa"], f11)
chk("F21", "mistral-nemo accuracy", 0.809, w11.loc["mistral-nemo", "cond_acc"], f11)
for gname, key, rate, n in [("Head", "head", 66.0, 153), ("Face", "face", 60.0, 95), ("Mouth/Ear/Eyeball", "mouth", 60.0, 35), ("Neck", "neck", 40.0, 25), ("D=0 (all other)", "other", 9.3, 729)]:
    chk("F22", "mistral-nemo silent assertion rate %s (%%)" % gname, rate, 100 * N["mn_%s_rate" % key], "w1_6_bodypart.csv", dec=1)
    chk("F22", "mistral-nemo n silent %s" % gname, n, N["mn_%s_n" % key], "w1_6_bodypart.csv")
chk("F23", "dense models", 19, N["size_n"], "w1_7_size.csv")
chk("F23", "Spearman rho", -0.662, N["size_rho"], "w1_7_size.csv")
chk("F23", "permutation p (about 0.002)", 0.002, N["size_p"], "w1_7_size.csv", tol=0.001, note="anchor stated as 'about 0.002'; obtained is %.4f (20,000 perms, seed 20261209; plain proportion %.4f)." % (N["size_p"], N["size_p_plain"]))
chk("F24", "regex unreported records", 1081, N["rx_unrep_n"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold unreported", 1039, N["rx_unrep_gold_unrep"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold not worn", 39, N["rx_unrep_gold_notworn"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold worn", 2, N["rx_unrep_gold_worn"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold uncertain", 1, N["rx_unrep_gold_unc"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "regex uncertain records", 145, N["rx_unc_n"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold worn", 73, N["rx_unc_gold_worn"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold not worn", 26, N["rx_unc_gold_notworn"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold unreported", 13, N["rx_unc_gold_unrep"], "w1_8_regex_crosstab_1500.csv")
chk("F24", "  gold uncertain", 33, N["rx_unc_gold_unc"], "w1_8_regex_crosstab_1500.csv")
chk("F32", "coder 1 = pre-label (1,500)", 1283, N["c1pre"], "w1_4_agreement.csv")
chk("F32", "coder 1 = pre-label (overlap 225)", 189, N["c1pre_ov"], "w1_4_agreement.csv")
chk("F32", "coder 2 = pre-label (overlap 225)", 202, N["c2pre_ov"], "w1_4_agreement.csv")
chk("F32", "coder 1 = coder 2 (overlap)", 204, N["c12"], "w1_4_agreement.csv")
chk("F32", "median gap coder 1 (s, rounded)", 3, N["pace1"], "w1_4_agreement.csv", dec=0, note="obtained %.2f s" % N["pace1"])
chk("F32", "median gap coder 2 (s, rounded)", 4, N["pace2"], "w1_4_agreement.csv", dec=0, note="obtained %.2f s" % N["pace2"])
chk("W1.3", "constant abstainer accuracy", 0.723, N["const_acc"], "w1_3_added_value.csv")
chk("W1.3", "constant abstainer kappa", 0.0, N["const_kappa"], "w1_3_added_value.csv", dec=3)

md = ["# Anchor check", "", "Expected values from the 2026-12-08 run; obtained values from the scripts in `R1/analysis/` (B=10,000, seed 20261209). Deterministic values compared at the printed precision; bootstrap interval ends compared with an absolute tolerance of 0.02 because the anchors used B=4,000 and another seed.", "",
      "| Anchor | Quantity | Expected | Obtained | Match | Output file | Note |", "|---|---|---|---|---|---|---|"]
for r in rows:
    md.append("| " + " | ".join(str(x) for x in r) + " |")
nbad = sum(1 for r in rows if r[4] == "NO")
md += ["", "Rows: %d; mismatches: %d." % (len(rows), nbad)]
open(os.path.join(OUT, "ANCHOR_CHECK.md"), "w", encoding="utf-8").write("\n".join(md))
print("anchor rows", len(rows), "mismatches", nbad)
for r in rows:
    if r[4] == "NO": print(r)

# ------------------------------------------------------------ numbers_r1.tex
tex = []
def mac(name, val):
    assert name.isalpha(), name
    tex.append("\\newcommand{\\num%s}{%s}" % (name, val))
pc = lambda v: hs(100 * v, 1)
f3 = lambda v: hs(v, 3)
mac("GoldOR", f3(N["goldOR"]))
mac("NSilent", "%d" % N["n_silent"]); mac("NDOne", "%d" % N["n_d1"])
mac("TotalParseFailures", "%d" % pan.parse_failures.sum())
mac("ZeroFailureModels", "%d" % (pan.parse_failures == 0).sum())
mac("ModelsWithFailures", "%d" % (w11.parse_failures > 0).sum())
for tag, m in [("MistralNemo", "mistral-nemo"), ("LlamaOneB", "llama-3.2-1b-instruct"), ("LlamaThreeB", "llama-3.2-3b-instruct"), ("GemmaFourB", "gemma-3-4b-it"),
               ("QwenSevenB", "qwen-2.5-7b-instruct"), ("MinistralThreeB", "ministral-3b-2512"), ("GPTMini", "gpt-5.4-mini")]:
    mac(tag + "Ratio", f3(w12.loc[m, "ratio"])); mac(tag + "RatioLo", f3(w12.loc[m, "ci_lo"])); mac(tag + "RatioHi", f3(w12.loc[m, "ci_hi"]))
    mac(tag + "CondKappa", f3(w11.loc[m, "cond_kappa"])); mac(tag + "CondAcc", f3(w11.loc[m, "cond_acc"]))
    mac(tag + "AssertRate", pc(w11.loc[m, "silent_assert_rate"]))
mac("LlamaThreeBFailures", "%d" % w11.loc["llama-3.2-3b-instruct", "parse_failures"])
mac("LlamaThreeBEEKappa", f3(w11.loc["llama-3.2-3b-instruct", "e2e_kappa"])); mac("LlamaThreeBEEAcc", f3(w11.loc["llama-3.2-3b-instruct", "e2e_acc"]))
mac("LlamaThreeBAssertLower", pc(w11.loc["llama-3.2-3b-instruct", "silent_assert_lower"])); mac("LlamaThreeBAssertUpper", pc(w11.loc["llama-3.2-3b-instruct", "silent_assert_upper"]))
mac("NExcludeOneBonf", "%d" % int(w12.excludes_1_bonferroni.sum())); mac("NExcludeOneAny", "%d" % int(w12.excludes_1_95.sum()))
mac("ConstAbstainAcc", f3(N["const_acc"])); mac("ConstAbstainKappa", f3(N["const_kappa"]))
mac("SpearmanKappaDist", f3(N["spearman_k_dist"])); mac("SpearmanKappaDistN", "%d" % N["spearman_k_dist_n"])
mac("KappaFour", f3(N["k4"])); mac("KappaFourLo", f3(N["k4lo"])); mac("KappaFourHi", f3(N["k4hi"])); mac("RawFour", f3(N["raw4"]))
mac("KappaThree", f3(N["k3"])); mac("KappaThreeLo", f3(N["k3lo"])); mac("KappaThreeHi", f3(N["k3hi"])); mac("RawThree", f3(N["raw3"])); mac("NThree", "%d" % N["n3"])
mac("KappaCollapsed", f3(N["kc"])); mac("KappaCollapsedLo", f3(N["kclo"])); mac("KappaCollapsedHi", f3(N["kchi"])); mac("RawCollapsed", f3(N["rawc"]))
mac("NUncertainEither", "%d" % N["n_unc_either"]); mac("NUncertain", "%d" % N["n_unc"]); mac("UncertainBound", pc(N["unc_bound"]))
mac("UncertainSingle", "%d" % N["unc_single"]); mac("UncertainAdjudicated", "%d" % N["unc_adj"]); mac("UncertainOverlap", "%d" % N["unc_overlap"]); mac("UncertainHead", "%d" % N["unc_head"])
mac("CoderOnePre", "{:,}".format(N["c1pre"])); mac("CoderOnePreOverlap", "%d" % N["c1pre_ov"]); mac("CoderTwoPreOverlap", "%d" % N["c2pre_ov"]); mac("CoderAgreeOverlap", "%d" % N["c12"])
mac("PaceCoderOne", "%.1f" % N["pace1"]); mac("PaceCoderTwo", "%.1f" % N["pace2"])
for k, tag in (("head", "Head"), ("face", "Face"), ("mouth", "MouthEarEye"), ("neck", "Neck"), ("other", "Other")):
    mac("MistralAssert" + tag, pc(N["mn_%s_rate" % k])); mac("MistralAssertN" + tag, "%d" % N["mn_%s_n" % k])
mac("SizeRho", f3(N["size_rho"])); mac("SizePerm", "%.4f" % N["size_p"]); mac("SizeN", "%d" % N["size_n"]); mac("SizeFamilies", "%d" % N["size_fam"])
mac("SizeCoef", f3(N["size_b"])); mac("SizeSE", f3(N["size_se"])); mac("SizeSECluster", f3(N["size_se_cl"]))
mac("GenCoef", f3(N["cur_b"])); mac("GenSE", f3(N["cur_se"])); mac("GenSECluster", f3(N["cur_se_cl"])); mac("SizeDispersion", "%.1f" % N["size_disp"])
mac("RegexAccA", f3(N["rxa_acc"])); mac("RegexKappaA", f3(N["rxa_k"])); mac("RegexAccB", f3(N["rxb_acc"])); mac("RegexKappaB", f3(N["rxb_k"]))
mac("RegexAssert", pc(N["rx_assert"])); mac("RegexRatio", f3(N["rx_ratio"])); mac("RegexRatioLo", f3(N["rx_lo"])); mac("RegexRatioHi", f3(N["rx_hi"]))
mac("WeightedGoldOR", f3(N["w_goldOR"])); mac("WeightedRatio", f3(N["w_ratio"]))
mac("WeightedAssertDOne", pc(N["w_assert_d1"])); mac("WeightedAssertDZero", pc(N["w_assert_d0"]))
mac("UnweightedAssertDOne", pc(N["u_assert_d1"])); mac("UnweightedAssertDZero", pc(N["u_assert_d0"]))
mac("CapableKappaDoubleMin", f3(N["kd_min"])); mac("CapableKappaDoubleMax", f3(N["kd_max"])); mac("CapableKappaDoubleMed", f3(N["kd_med"]))
mac("CapableKappaSingleMin", f3(N["ks_min"])); mac("CapableKappaSingleMax", f3(N["ks_max"])); mac("CapableKappaSingleMed", f3(N["ks_med"]))
mac("DisagreeOne", "%d" % N["dis1"]); mac("DisagreeNine", "%d" % N["dis9"]); mac("DisagreeTwelve", "%d" % N["dis12"]); mac("DisagreeFifteen", "%d" % N["dis15"])
mac("FrameN", "{:,}".format(N["frame_n"])); mac("NStrata", "%d" % N["n_strata"]); mac("NStrataSampled", "%d" % N["n_strata_sampled"])
# end-to-end columns of Table 4 (W1.1) and the regex row (W1.8): per-model values read as \numEE{Acc|Kappa}{<model id>}
tex.append(r"\newcommand{\numEE}[2]{\csname numEE#1@#2\endcsname}")
for m, r in w11[w11.set == "panel"].iterrows():
    tex.append(r"\expandafter\def\csname numEEAcc@%s\endcsname{%s}" % (m, f3(r.e2e_acc)))
    tex.append(r"\expandafter\def\csname numEEKappa@%s\endcsname{%s}" % (m, f3(r.e2e_kappa)))
cap = w11[(w11.set == "panel") & ~w11.index.isin(["mistral-nemo", "llama-3.2-1b-instruct", "llama-3.2-3b-instruct"])]
assert len(cap) == 18
# the capable model with the highest conditional kappa has the lowest end-to-end kappa (stated in Section 6.1)
assert cap.cond_kappa.idxmax() == "qwen3.5-9b" and cap.e2e_kappa.idxmin() == "qwen3.5-9b"
assert cap.cond_kappa.rank(ascending=False)["qwen3.5-397b-a17b"] == 2 and cap.e2e_kappa.rank(ascending=False)["qwen3.5-397b-a17b"] == 17
mac("EECapableKappaMin", f3(cap.e2e_kappa.min())); mac("EECapableKappaMax", f3(cap.e2e_kappa.max()))
rb = w8.set_index("variant").loc["b_uncertain_as_not_stated"]
mac("RegexAbst", hs(100 - 100 * rb.silent_assert_rate_all_silent, 1)); mac("RegexOR", hs(rb.OR_regex, 2))
open(os.path.join(OUT, "numbers_r1.tex"), "w").write("% Generated by R1/analysis/w1_final.py\n" + "\n".join(tex) + "\n")
print("macros", len(tex))
log_run("w1_final.py", t0)
