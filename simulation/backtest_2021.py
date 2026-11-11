"""
Backtest: could this modelling approach have called the Melaka state election of 20 Nov 2021?

Uses the same engine idea as melaka_2026_model.py (community vote split x seat make-up x seat error), adapted
because 2021 was BN v PH v PN in all 28 seats, not a two-bloc pact contest.

Test A, blind forecast. Support by community is derived mechanically from GE14 (2018) parliament results, plus
one stated rule: Bersatu leaves PH and joins PAS in PN. No 2021 result enters any parameter.
Caveat: the author had already seen the 2021 results, so the test is rule-bound, not truly blind.

Test B, leave-one-out. Fit community support on 27 seats' actual 2021 results and predict the 28th.
This asks how much a seat's ethnic make-up can explain, even knowing the statewide mood.

Run from this folder: python backtest_2021.py
"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

D = sys.argv[1] if len(sys.argv) > 1 else "../data/raw/"
PARTIES = ["BN", "PH", "PN"]

df = pd.read_csv("melaka_inputs.csv")
df["seat_code"] = df.seat.str[:3]
v = pd.read_csv(D + "voters_ge15.csv")
v = v[v.state == "Melaka"].assign(seat_code=lambda x: "N" + x.dun.str[2:4])[["seat_code", "total_ge14"]]
df = df.merge(v, on="seat_code")
actual_votes = df[["bn21", "ph21", "pn21"]].values.astype(float)
actual_total = df[["bn21", "ph21", "pn21", "oth21"]].sum(axis=1).values.astype(float)
actual_share = actual_votes / actual_total[:, None]
actual_win = actual_votes.argmax(axis=1)
assert list(np.bincount(actual_win)) == [21, 5, 2]

# Candidate types in 2021 (Wikipedia candidate table)
BN_NONMALAY = {"N07", "N08", "N14", "N16", "N19", "N20", "N22", "N24"}
PN_NONMALAY = {"N08", "N10", "N16", "N19", "N20", "N22"}

# ---------- Fixed before the first scored run ----------
INDIAN = dict(BN=0.30, PH=0.65, PAS=0.05)      # six parliament seats cannot identify this group, so it is assumed
RULE = dict(
    defect=0.50, defect_sd=0.15,               # share of PH's Malay vote that leaves with Bersatu to PN
    defect_C=0.03,                             # share of PH's Chinese vote going to PN
    malay_sd=0.05, chinese_sd=0.05,            # statewide uncertainty
    t_M=0.69, t_C=0.58, t_I=0.62, t_sd=0.04,   # low Covid-era turnout; Sabah 2020 was 66.6%, Ilham Centre expected under 70%
    seat_sd=0.05, parl_sd=0.02, other=0.015,   # same seat error as the 2026 model; no 2021 carry-over
    mult_bn_c=0.7,                             # UMNO candidates' discount on Chinese support, as in the 2026 model
    pn_c_gerakan=0.10, pn_c_other=0.03,
)


def fit_ge14():
    """Estimate Malay and Chinese support for BN, PH and PAS from the six GE14 parliament seats."""
    k = pd.read_csv(D + "candidates_ge14.csv")
    k = k[k.state == "Melaka"].copy()
    k["side"] = k.party.map(lambda s: "BN" if "BARISAN" in s else "PAS" if "PAS" in s else "PH" if "PKR" in s else "OTH")
    g = k.pivot_table(index="parlimen", columns="side", values="votes", aggfunc="sum").fillna(0)
    shares = g[["BN", "PH", "PAS"]].div(g.sum(axis=1), axis=0)
    w = df.groupby("parlimen").apply(
        lambda d: pd.Series({c: np.average(d[c], weights=d.total_ge14) for c in "MCI"}), include_groups=False
    ).loc[shares.index]
    y = shares.values
    ind = np.array([INDIAN["BN"], INDIAN["PH"], INDIAN["PAS"]])

    def loss(x):
        m, c = x[:3], x[3:]
        pred = np.outer(w.M, m) + np.outer(w.C, c) + np.outer(w.I, ind)
        return ((pred - y) ** 2).sum()

    cons = [{"type": "eq", "fun": lambda x: x[:3].sum() - 1}, {"type": "eq", "fun": lambda x: x[3:].sum() - 1}]
    r = minimize(loss, [0.45, 0.4, 0.15, 0.1, 0.88, 0.02], bounds=[(0, 1)] * 6, constraints=cons, method="SLSQP")
    m, c = r.x[:3], r.x[3:]
    rmse = np.sqrt(r.fun / y.size)
    return dict(BN=m[0], PH=m[1], PAS=m[2]), dict(BN=c[0], PH=c[1], PAS=c[2]), rmse


def simulate(mal, chi, n=40_000, seed=11, **over):
    p = {**RULE, **over}
    rng = np.random.default_rng(seed)
    k = len(df)
    M, C, I = (df[c].values[None, :] for c in "MCI")
    d = np.clip(rng.normal(p["defect"], p["defect_sd"], n), 0, 1)[:, None]
    z_m = rng.normal(0, p["malay_sd"], n)[:, None]    # moves Malay votes between BN and the PH+PN pool
    z_c = rng.normal(0, p["chinese_sd"], n)[:, None]  # moves Chinese votes between PH and BN
    t_M = rng.normal(p["t_M"], p["t_sd"], n)[:, None]
    t_C = rng.normal(p["t_C"], p["t_sd"], n)[:, None]
    t_I = rng.normal(p["t_I"], p["t_sd"], n)[:, None]

    m_bn = np.clip(mal["BN"] + z_m, 0.02, 0.95)
    rest = (1 - m_bn) / (mal["PH"] + mal["PAS"])
    m_ph = mal["PH"] * rest * (1 - d)
    m_pn = (mal["PAS"] + mal["PH"] * d) * rest

    bn_nm = df.seat_code.isin(BN_NONMALAY).values[None, :]
    pn_nm = df.seat_code.isin(PN_NONMALAY).values[None, :]
    c_bn = np.clip(chi["BN"] + z_c, 0.01, 0.6) * np.where(bn_nm, 1.0, p["mult_bn_c"])
    c_pn = np.where(pn_nm, p["pn_c_gerakan"], p["pn_c_other"])
    c_ph = np.clip(1 - c_bn - c_pn - p["defect_C"], 0, 1)

    bn = M * t_M * m_bn + C * t_C * c_bn + I * t_I * INDIAN["BN"]
    ph = M * t_M * m_ph + C * t_C * c_ph + I * t_I * INDIAN["PH"]
    pn = M * t_M * m_pn + C * t_C * c_pn + I * t_I * INDIAN["PAS"]
    tot = bn + ph + pn
    s = np.stack([bn / tot, ph / tot, pn / tot], axis=2) * (1 - p["other"])

    parl_ids = df.parlimen.astype("category").cat.codes.values
    for j in range(3):
        s[:, :, j] += rng.normal(0, p["parl_sd"], (n, parl_ids.max() + 1))[:, parl_ids]
        s[:, :, j] += rng.normal(0, p["seat_sd"], (n, k))
    s = np.clip(s, 0.001, None)
    s = s / s.sum(axis=2, keepdims=True) * (1 - p["other"])
    w = s.argmax(axis=2)
    return dict(share=s, win=w, seats=np.stack([(w == j).sum(axis=1) for j in range(3)], axis=1),
                probs=np.stack([(w == j).mean(axis=0) for j in range(3)], axis=1),
                turnout=((M * t_M + C * t_C + I * t_I) * df.total_ge14.values).sum(axis=1) / df.total_ge14.sum())


def brier(probs, win):
    y = np.eye(3)[win]
    return ((probs - y) ** 2).sum(axis=1).mean()


def report(label, r):
    pick = r["probs"].argmax(axis=1)
    med = np.median(r["seats"], axis=0)
    lo, hi = np.percentile(r["seats"], [5, 95], axis=0)
    share_mean = (r["share"] * actual_total[None, :, None]).sum(axis=1).mean(axis=0) / actual_total.sum()
    mae = np.abs(r["share"].mean(axis=0) - actual_share).mean(axis=0)
    slo, shi = np.percentile(r["share"], [5, 95], axis=0)
    cover = ((actual_share >= slo) & (actual_share <= shi)).mean(axis=0)
    print(f"\n{label}")
    print("  Seats  " + "  ".join(f"{q} {med[j]:.0f} [{lo[j]:.0f}-{hi[j]:.0f}]" for j, q in enumerate(PARTIES)) + "   (actual BN 21, PH 5, PN 2)")
    print(f"  Most-likely winner correct: {(pick == actual_win).sum()}/28   Brier {brier(r['probs'], actual_win):.3f}")
    print("  Statewide vote  " + "  ".join(f"{q} {share_mean[j]:.1%}" for j, q in enumerate(PARTIES)) + "   (actual BN 38.4%, PH 35.8%, PN 24.3%)")
    print("  Seat vote error (mean abs, pts)  " + "  ".join(f"{q} {mae[j]*100:.1f}" for j, q in enumerate(PARTIES)))
    print("  Actual seat share inside 90% range  " + "  ".join(f"{q} {cover[j]:.0%}" for j, q in enumerate(PARTIES)))
    print(f"  P(BN>=15) {(r['seats'][:, 0] >= 15).mean():.1%}   P(BN>=19) {(r['seats'][:, 0] >= 19).mean():.1%}   P(BN>=21) {(r['seats'][:, 0] >= 21).mean():.1%}   turnout {r['turnout'].mean():.0%} (actual 65.85%)")
    return pick


mal, chi, rmse = fit_ge14()
print("GE14-derived support, fixed before scoring")
print("  Malay  ", {k: round(float(v), 3) for k, v in mal.items()})
print("  Chinese", {k: round(float(v), 3) for k, v in chi.items()})
print(f"  Fit error on six GE14 seats: {rmse*100:.1f} pts")

blind = simulate(mal, chi)
pick = report("TEST A: blind three-way forecast", blind)

print("\nTest A, sensitivity to the one judgement call (share of PH's Malay vote leaving with Bersatu)")
for d in [0.2, 0.35, 0.5, 0.65, 0.8]:
    r = simulate(mal, chi, n=15000, defect=d, defect_sd=0.05)
    m = np.median(r["seats"], axis=0)
    print(f"  {d:.0%}: BN {m[0]:.0f} PH {m[1]:.0f} PN {m[2]:.0f}; correct {(r['probs'].argmax(axis=1) == actual_win).sum()}/28")

# ---------- Test B: leave-one-out on actual 2021 ----------
X = df[["M", "C", "I"]].values
Y = actual_share
pred = np.zeros_like(Y)
for i in range(28):
    tr = np.arange(28) != i
    b = np.linalg.lstsq(X[tr], Y[tr], rcond=None)[0]
    pred[i] = X[i] @ b
loo_err = pred - Y
sd = loo_err.std(axis=0, ddof=1)
rng = np.random.default_rng(3)
sim = pred[None] + rng.normal(0, 1, (40_000, 28, 3)) * sd
wl = sim.argmax(axis=2)
loo = dict(share=sim, win=wl, seats=np.stack([(wl == j).sum(axis=1) for j in range(3)], axis=1),
           probs=np.stack([(wl == j).mean(axis=0) for j in range(3)], axis=1), turnout=np.full(40_000, np.nan))
pick_loo = report("TEST B: leave-one-out, knowing the statewide mood", loo)
print("  Seat error sd (pts)  " + "  ".join(f"{q} {sd[j]*100:.1f}" for j, q in enumerate(PARTIES)))

# ---------- Benchmarks ----------
name = df.seat.str[4:]
print("\nBenchmarks")
always_bn = (actual_win == 0).sum()
print(f"  Hindsight 'BN everywhere': {always_bn}/28 (needs the answer to know BN was the right party to pick)")
rule = np.where(df.M.values < 0.5, 1, 0)
print(f"  Simple rule, PH if under 50% Malay, else BN: {(rule == actual_win).sum()}/28")
ILHAM_BN = {"Ayer Limau", "Ayer Molek", "Kuala Linggi", "Lendu", "Merlimau", "Rim", "Serkam", "Sungai Rambai", "Sungai Udang", "Taboh Naning", "Telok Mas"}
ILHAM_PH = {"Ayer Keroh", "Bandar Hilir", "Bukit Katil", "Duyong", "Kesidang", "Kota Laksamana", "Paya Rumput"}
il = name.map(lambda s: 0 if s in ILHAM_BN else 1 if s in ILHAM_PH else -1).values
assert (il == 0).sum() == 11 and (il == 1).sum() == 7
called = il >= 0
print(f"  Ilham Centre poll (19 Nov 2021): called {called.sum()} seats, {(il[called] == actual_win[called]).sum()} correct; 10 left uncertain")
print(f"  Model on Ilham's 18 called seats: {(pick[called] == actual_win[called]).sum()}/18; on its 10 uncertain seats: {(pick[~called] == actual_win[~called]).sum()}/10")

# ---------- Seat table ----------
out = pd.DataFrame({"seat": df.seat, "malay_est": df.M.round(3), "actual": [PARTIES[i] for i in actual_win],
                    "blind_pick": [PARTIES[i] for i in pick], "blind_p_actual": blind["probs"][np.arange(28), actual_win].round(3),
                    "loo_pick": [PARTIES[i] for i in pick_loo], "loo_p_actual": loo["probs"][np.arange(28), actual_win].round(3),
                    "bn_actual": Y[:, 0].round(3), "bn_blind": blind["share"].mean(axis=0)[:, 0].round(3),
                    "ph_actual": Y[:, 1].round(3), "ph_blind": blind["share"].mean(axis=0)[:, 1].round(3),
                    "pn_actual": Y[:, 2].round(3), "pn_blind": blind["share"].mean(axis=0)[:, 2].round(3)})
out.to_csv("backtest_2021_seats.csv", index=False)
print("\n" + out.to_string(index=False))

# Calibration: when the model says x%, does it happen x% of the time?
p = blind["probs"][np.arange(28), pick]
ok = pick == actual_win
print("\nCalibration of blind picks")
for a, b in [(0.33, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]:
    mask = (p >= a) & (p < b)
    if mask.any():
        print(f"  stated {a:.0%}-{min(b,1):.0%}: {mask.sum()} seats, average stated {p[mask].mean():.0%}, actually right {ok[mask].mean():.0%}")
