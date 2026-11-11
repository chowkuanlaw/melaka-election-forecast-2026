"""
Melaka state election (14 Nov 2026): seat forecast, version 4.

Method: a Monte Carlo model of how Malay, Chinese and Indian voters split, applied to each seat's
estimated make-up, the actual 2026 line-up, and that seat's over- or under-performance in 2021.
Statewide shocks are shared across seats, so a good night for one side moves many seats together.

The group-support numbers below are assumptions anchored on published estimates. No Melaka poll was
available. They were not fitted to 2026 Melaka results, because none exist yet.

Inputs come from prep_data.py: melaka_inputs.csv, ns_inputs.csv
Run: python melaka_2026_model.py
"""
import numpy as np
import pandas as pd

BASE = dict(
    # Malay support for PH. On corrected seat make-up, NS 2026 needs 9% to match PH's actual vote (published estimate: about 8%),
    # Melaka GE15 less the NS swing needs 6.5%, and the 2021 Melaka seat fit gives 6.7%. PH's own target is 30%.
    ph_M=0.08, ph_M_sd=0.05,
    # Chinese and Indian support for an MCA/MIC candidate. Everyone else goes to PH or a third party.
    bloc_C=0.11, bloc_C_sd=0.04,
    bloc_I=0.38, bloc_I_sd=0.12,
    # Discount on non-Malay support by the bloc's candidate type
    mult_C={"BN-nonMalay": 1.0, "BN": 0.7, "PN": 0.35},
    mult_I={"BN-nonMalay": 1.0, "BN": 0.9, "PN": 0.5},
    # Turnout by group. Negeri Sembilan 2026 estimates were 78% Malay, 62% Chinese.
    t_M=0.76, t_M_sd=0.04, t_C=0.60, t_C_sd=0.05, t_I=0.68, t_I_sd=0.05,
    # Pact friction: Malay voters who do not follow the pact. Half stay home, half go to the opposition.
    leak=0.03, leak_sd=0.02,
    # Extra friction when BN voters are asked to back a PN candidate
    pn_penalty=0.04, pn_penalty_sd=0.02,
    # Third parties (Bersama, independents and others), share of each group
    third_M=0.02, third_C=0.04, third_I=0.04,
    # Bersatu: own Malay vote; share of PH voters who follow it where PH stands aside
    ber_own=0.05, ber_own_sd=0.025, tau_M=0.75, tau_N=0.60, tau_sd=0.12,
    # Incumbent in a seat where the 2021 carry-over is not applied (PH stands aside). Version 3 wrongly gave this
    # to Bersatu in Sungai Udang and Bemban. The candidate list shows Bemban's 2021 winner is now PN's candidate,
    # and Sungai Udang's 2021 winner is not standing.
    incumbent_shift=0.03,
    # Seat-level error, in vote share moved between bloc and opposition.
    # The 2023 state elections left 5-9 points unexplained by ethnicity alone. The 2021 Melaka backtest measured 6-8.
    rho=0.5, seat_sd=0.07, parl_sd=0.02,
)
BLOC_INCUMBENT_NO_CARRY = {"N24"}   # positive shift = towards BN-PN


def beta(rng, mean, sd, n):
    nu = max(mean * (1 - mean) / sd**2 - 1, 2.0)
    return rng.beta(mean * nu, (1 - mean) * nu, n)[:, None]


def simulate(df, n=40_000, seed=7, **over):
    p = {**BASE, **over}
    rng = np.random.default_rng(seed)
    k = len(df)
    M, C, I = (df[g].values[None, :] for g in "MCI")

    ph_M = beta(rng, p["ph_M"], p["ph_M_sd"], n)
    bloc_C_base = beta(rng, p["bloc_C"], p["bloc_C_sd"], n)
    bloc_I_base = beta(rng, p["bloc_I"], p["bloc_I_sd"], n)
    t_M = rng.normal(p["t_M"], p["t_M_sd"], n)[:, None]
    t_C = rng.normal(p["t_C"], p["t_C_sd"], n)[:, None]
    t_I = rng.normal(p["t_I"], p["t_I_sd"], n)[:, None]
    leak = beta(rng, p["leak"], p["leak_sd"], n)
    pen = beta(rng, p["pn_penalty"], p["pn_penalty_sd"], n)
    ber_own = beta(rng, p["ber_own"], p["ber_own_sd"], n)
    tau_M = np.clip(rng.normal(p["tau_M"], p["tau_sd"], n), 0, 1)[:, None]
    tau_N = np.clip(rng.normal(p["tau_N"], p["tau_sd"], n), 0, 1)[:, None]

    is_pn = (df.bloc_party == "PN").values[None, :]
    no_ph = (df.opp_party == "Bersatu").values[None, :]
    splits = df.bersatu_splits_ph.values[None, :].astype(bool)
    third = df.third_party.values[None, :].astype(bool)
    mC = df.bloc_party.map(p["mult_C"]).values[None, :]
    mI = df.bloc_party.map(p["mult_I"]).values[None, :]

    th_M = third * p["third_M"] + splits * (ber_own * 0.8)
    th_C = third * p["third_C"] + splits * 0.02
    th_I = third * p["third_I"] + splits * 0.02

    # Malay voters
    bloc_M = np.clip(1 - ph_M - th_M, 0, 1)
    if_no_ph = bloc_M - ber_own * 0.8   # Bersatu's own vote comes mainly from the bloc
    bloc_M = np.where(no_ph, if_no_ph, bloc_M)
    lost = bloc_M * (leak + is_pn * pen)
    bloc_M = bloc_M - lost
    opp_M = np.where(no_ph, ph_M * tau_M + ber_own, ph_M) + lost * 0.5

    # Non-Malay voters
    bC, bI = bloc_C_base * mC, bloc_I_base * mI
    opp_C = np.where(no_ph, (1 - bC - th_C) * tau_N, 1 - bC - th_C)
    opp_I = np.where(no_ph, (1 - bI - th_I) * tau_N, 1 - bI - th_I)

    bloc = M * t_M * bloc_M + C * t_C * bC + I * t_I * bI
    opp = M * t_M * opp_M + C * t_C * opp_C + I * t_I * opp_I
    oth = M * t_M * th_M + C * t_C * th_C + I * t_I * th_I
    total = bloc + opp + oth

    # Seat and parliament-level effects, moving vote share between bloc and opposition
    parl_ids = df.parlimen.astype("category").cat.codes.values
    parl = rng.normal(0, p["parl_sd"], (n, parl_ids.max() + 1))[:, parl_ids]
    carry = np.where(no_ph[0], 0, df.res21.values) * p["rho"]
    inc = -(df.code.isin(BLOC_INCUMBENT_NO_CARRY).values * p["incumbent_shift"])
    delta = (carry + inc + parl + rng.normal(0, p["seat_sd"], (n, k))) * total
    bloc = np.clip(bloc - delta, 0, None)
    opp = np.clip(opp + delta, 0, None)
    oth = oth * rng.lognormal(0, 0.3, (n, k))

    w = np.stack([bloc, opp, oth]).argmax(axis=0)
    roll = df.roll22.values
    denom = ((bloc + opp + oth) * roll).sum(axis=1)
    return dict(
        bloc_seats=(w == 0).sum(axis=1), opp_seats=(w == 1).sum(axis=1), oth_seats=(w == 2).sum(axis=1),
        ph_seats=((w == 1) & ~no_ph).sum(axis=1), ber_seats=((w == 1) & no_ph).sum(axis=1),
        pn_seats=((w == 0) & is_pn).sum(axis=1),
        p_bloc=(w == 0).mean(axis=0), p_opp=(w == 1).mean(axis=0),
        margin=np.median((bloc - opp) / (bloc + opp + oth), axis=0),
        opp_seat_share=(opp / (bloc + opp + oth)).mean(axis=0),
        bloc_share=(bloc * roll).sum(axis=1) / denom, opp_share=(opp * roll).sum(axis=1) / denom,
        ph_share=(np.where(no_ph, 0, opp) * roll).sum(axis=1) / denom,
        turnout=((M * t_M + C * t_C + I * t_I) * roll).sum(axis=1) / roll.sum(),
    )


def backtest_ns():
    """Replay Negeri Sembilan 2026 from published estimates, tuning Indian support to PH's vote, then compare seats."""
    ns = pd.read_csv("ns_inputs.csv")
    ns["code"] = ns.dun.str[:4]
    ns["bloc_party"], ns["opp_party"] = "BN", "PH"
    ns["bersatu_splits_ph"], ns["third_party"], ns["res21"], ns["roll22"] = 0, 1, 0.0, 1
    params = dict(ph_M=0.08, ph_M_sd=0.015, bloc_C=0.09, bloc_C_sd=0.02, t_M=0.78, t_M_sd=0.02, t_C=0.62, t_C_sd=0.02,
                  third_M=0.03, third_C=0.02, third_I=0.03, rho=0)
    # Indian support is unpublished, so it is the one free parameter: tune it to PH's actual 39.7%, then check seats.
    grid = np.arange(0.01, 0.85, 0.01)
    errs = [abs(simulate(ns, n=3000, bloc_I=b, bloc_I_sd=0.03, **params)["opp_share"].mean() - 0.397) for b in grid]
    b = grid[int(np.argmin(errs))]
    r = simulate(ns, bloc_I=b, bloc_I_sd=0.03, **params)
    lo, hi = np.percentile(r["opp_seats"], [5, 95])
    print(f"NS 2026 replay: implied Indian support for bloc {b:.0%}; PH vote {r['opp_share'].mean():.1%} (actual 39.7%); "
          f"PH seats median {np.median(r['opp_seats']):.0f} [{lo:.0f}-{hi:.0f}] (actual 11); "
          f"bloc seats median {np.median(r['bloc_seats']):.0f} (actual 25)")
    if b <= grid[0] + 0.05 or abs(r["opp_share"].mean() - 0.397) > 0.01:
        print("   WARNING: free parameter at its limit or vote share not matched; PH vote is under-predicted")
    for name in ["N.01 Chennah", "N.32 Linggi"]:
        i = ns.index[ns.dun == name][0]
        print(f"   {name}: P(PH win) {r['p_opp'][i]:.0%} (PH lost it)")
    # Alternative: hold Indian support at a neutral 30% and let Malay support for PH take up the shortfall instead
    errs = [abs(simulate(ns, n=3000, **{**params, "ph_M": m}, bloc_I=0.30, bloc_I_sd=0.03)["opp_share"].mean() - 0.397) for m in np.arange(0.05, 0.25, 0.005)]
    m = np.arange(0.05, 0.25, 0.005)[int(np.argmin(errs))]
    r = simulate(ns, **{**params, "ph_M": m}, bloc_I=0.30, bloc_I_sd=0.03)
    lo, hi = np.percentile(r["opp_seats"], [5, 95])
    print(f"NS alternative: Malay PH {m:.1%} needed for 39.7%; PH vote {r['opp_share'].mean():.1%}; PH seats median {np.median(r['opp_seats']):.0f} [{lo:.0f}-{hi:.0f}] (actual 11)")


def line(label, r):
    lo, hi = np.percentile(r["bloc_seats"], [5, 95])
    plo, phi = np.percentile(r["opp_seats"], [5, 95])
    print(f"{label:<36} bloc {np.median(r['bloc_seats']):>3.0f} [{lo:>2.0f}-{hi:>2.0f}]  opp {np.median(r['opp_seats']):>3.0f} [{plo:>2.0f}-{phi:>2.0f}]  "
          f"P(>=15) {(r['bloc_seats'] >= 15).mean():>6.1%}  P(>=19) {(r['bloc_seats'] >= 19).mean():>6.1%}  "
          f"bloc {r['bloc_share'].mean():.1%} opp {r['opp_share'].mean():.1%}  turnout {r['turnout'].mean():.0%}")


if __name__ == "__main__":
    df = pd.read_csv("melaka_inputs.csv")
    backtest_ns()
    print()
    base = simulate(df)
    line("Base", base)
    line("Malay PH 14% (version 2 assumption)", simulate(df, ph_M=0.14))
    line("PH Malay 20% (Adly: 'a few seats')", simulate(df, ph_M=0.20, ph_M_sd=0.03))
    line("PH Malay 30% (PH target)", simulate(df, ph_M=0.30, ph_M_sd=0.03))
    line("Chinese turnout falls to 50%", simulate(df, t_C=0.50, t_C_sd=0.03))
    line("Chinese turnout rises to 72%", simulate(df, t_C=0.72, t_C_sd=0.03))
    line("Pact leaks (10% of bloc Malays)", simulate(df, leak=0.10, leak_sd=0.03))
    line("Bersatu transfer fails", simulate(df, tau_M=0.45, tau_N=0.30))
    line("Bersatu transfer works", simulate(df, tau_M=0.90, tau_N=0.85))
    line("Double the seat-level error", simulate(df, seat_sd=0.14, parl_sd=0.04))
    print("\nMalay-support sweep (median bloc seats, P(bloc>=15), P(bloc>=19), opp vote)")
    for m in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        r = simulate(df, n=15000, ph_M=m, ph_M_sd=0.02)
        print(f"  {m:.0%}: {np.median(r['bloc_seats']):.0f}  {(r['bloc_seats'] >= 15).mean():.1%}  {(r['bloc_seats'] >= 19).mean():.1%}  {r['opp_share'].mean():.1%}")
    g = pd.read_csv("melaka_ge15_parliament.csv").set_index("parlimen")
    g["ph15"] = g.PH / g[["BN", "PH", "PN", "OTH"]].sum(axis=1)
    pred = df.assign(s=base["opp_seat_share"]).groupby("parlimen").apply(lambda d: np.average(d.s, weights=d.roll22), include_groups=False)
    print("\nOpposition share by parliament seat, model 2026 v GE15 PH\n", pd.DataFrame({"model26": pred, "ge15": g.ph15}).round(3).assign(gap=lambda d: (d.model26 - d.ge15).round(3)).to_string())
    print(f"\nBase detail: PH seats median {np.median(base['ph_seats']):.0f}, Bersatu {np.median(base['ber_seats']):.0f}, "
          f"third-party {base['oth_seats'].mean():.2f}, PN seats within bloc {np.median(base['pn_seats']):.0f}")
    print("Seat count distribution, bloc:", {int(s): f"{(base['bloc_seats'] == s).mean():.1%}" for s in range(14, 29) if (base['bloc_seats'] == s).mean() > 0.005})

    out = df[["seat", "bloc_party", "opp_party"]].copy()
    out["ph21_share"] = (df.ph21 / df[["bn21", "ph21", "pn21", "oth21"]].sum(axis=1)).round(3)
    out["malay_est"] = df.M.round(3)
    out["median_margin_bloc_minus_opp"] = base["margin"].round(3)
    out["p_bloc"] = base["p_bloc"].round(3)
    out["p_opposition"] = base["p_opp"].round(3)
    out["battleground"] = ((out.p_bloc > 0.1) & (out.p_bloc < 0.9)).astype(int)
    out.sort_values("p_opposition", ascending=False).to_csv("melaka_2026_seat_forecast.csv", index=False)
    print("\n" + out.sort_values("p_opposition", ascending=False).to_string(index=False))
