"""Build model inputs from open data (Thevesh/analysis-election-msia) plus the 2021 seat results and 2026 line-ups."""
import sys
import numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "../data/raw/"
c = pd.read_csv(D + "census_dun.csv"); v = pd.read_csv(D + "voters_ge15.csv"); p = pd.read_csv(D + "candidates_prn15.csv")

# Census counts everyone, but voters skew older and more Chinese, and census Malay counts include students who vote elsewhere.
# v3: convert census shares to voter shares using reported voter-roll figures, which involve no election results.
# Sources: The Edge and The Vibes (2026 roll), FMT (Nov 2021), The Malaysian Insight (2021). Format (Malay, Chinese, Indian).
ANCHORS = {
    "N02": (.925, None, None), "N10": (.64, .23, .11), "N12": (.81, None, None), "N14": (.669, .286, .023),
    "N16": (.4172, .4916, .0812), "N17": (.635, .297, .0426), "N19": (.37, .57, .05), "N20": (None, .85, None),
    "N21": (.60, .35, .05), "N22": (None, .77, None), "N23": (.74, None, None), "N24": (.61, .22, .16),
}
_lg = lambda p: np.log(p / (1 - p))
_il = lambda x: np.exp(x) / (1 + np.exp(x))
_c = c[c.state == "Melaka"].assign(k=lambda d: "N" + d.dun.str[2:4]).set_index("k")
_cc = np.array([k for k, a in ANCHORS.items() if a[1] is not None])
_x = _lg(_c.loc[_cc].ethnicity_proportion_chinese.values / 100)
_y = _lg(np.array([ANCHORS[k][1] for k in _cc]))
CH_B, CH_A = np.polyfit(_x, _y, 1)
_ii = [k for k, a in ANCHORS.items() if a[2] is not None]
IN_F = float(np.sum([ANCHORS[k][2] for k in _ii]) / (_c.loc[_ii].ethnicity_proportion_indian.sum() / 100))
print(f"Census to voter conversion: logit(Chinese voters) = {CH_A:.3f} + {CH_B:.3f} logit(census Chinese); Indian x {IN_F:.2f}")


def weights(df, a=None, b=None, f=None):
    a, b, f = (CH_A, CH_B, IN_F) if a is None else (a, b, f)
    ch = _il(a + b * _lg(np.clip(df.ethnicity_proportion_chinese / 100, .005, .99)))
    i = np.clip(df.ethnicity_proportion_indian / 100 * f, 0, .4)
    i = np.minimum(i, (1 - ch) * .6)
    return 1 - ch - i, ch, i


# Leave-one-out check of the conversion against reported shares, compared with the old fixed-factor method
_rows = []
for k, a_ in ANCHORS.items():
    if a_[0] is None:
        continue
    tr = [q for q in _cc if q != k]
    b1, a1 = np.polyfit(_lg(_c.loc[tr].ethnicity_proportion_chinese.values / 100), _lg(np.array([ANCHORS[q][1] for q in tr])), 1)
    m1 = weights(_c.loc[[k]], a1, b1, IN_F)[0].iloc[0]
    d = _c.loc[k]
    old = d.ethnicity_proportion_bumi / (d.ethnicity_proportion_bumi + 1.31 * d.ethnicity_proportion_chinese + 1.15 * d.ethnicity_proportion_indian)
    _rows.append((k, a_[0], round(float(old), 3), round(float(m1), 3)))
_t = pd.DataFrame(_rows, columns=["seat", "reported_malay", "old_method", "new_method_loo"])
print(_t.to_string(index=False))
print(f"Mean abs error in Malay share: old {abs(_t.old_method - _t.reported_malay).mean()*100:.1f} pts, new (leave-one-out) {abs(_t.new_method_loo - _t.reported_malay).mean()*100:.1f} pts")

r21 = pd.read_csv("../data/raw/melaka_2021_results.csv")  # Malay Mail seat listing; sums match the published party totals
r21["code"] = r21.seat.str[:3].str.replace("N", "N.")

mk = c[c.state == "Melaka"].copy(); mk["code"] = mk.dun.str[:4]
mk["M"], mk["C"], mk["I"] = weights(mk)
for _k, (_m, _ch, _in) in ANCHORS.items():   # where a seat's roll was reported, use the reported figures
    _idx = mk.index[mk.code == "N." + _k[1:]][0]
    m0, c0, i0 = mk.loc[_idx, ["M", "C", "I"]]
    if _m is not None and _ch is not None:
        _t3 = _m + _ch + _in; mk.loc[_idx, ["M", "C", "I"]] = [_m / _t3, _ch / _t3, _in / _t3]
    elif _m is not None:
        mk.loc[_idx, ["M", "C", "I"]] = [_m, (1 - _m) * c0 / (c0 + i0), (1 - _m) * i0 / (c0 + i0)]
    else:
        mk.loc[_idx, ["M", "C", "I"]] = [(1 - _ch) * m0 / (m0 + i0), _ch, (1 - _ch) * i0 / (m0 + i0)]
vm = v[v.state == "Melaka"].copy(); vm["code"] = vm.dun.str[:4]
out = r21.merge(mk[["code", "parlimen", "M", "C", "I"]], on="code").merge(vm[["code", "total"]].rename(columns={"total": "roll22"}), on="code")

# 2026 contests (The Star 1 Nov, Malay Mail 31 Oct, The Edge 31 Oct). PN's five seats: Paya Rumput, Kesidang and
# Bukit Katil are named; Ayer Keroh (Gan Peng Lam) and Bemban (Bersatu v PN clash) are named elsewhere.
PN = {"N13", "N19", "N17", "N16", "N24"}
MCA_MIC = {"N07", "N08", "N14", "N20", "N22"}   # N20, N22, N08, N14 named MCA; N07 is MIC's 2021 seat (assumed)
NO_PH = {"N04", "N12", "N11", "N24"}            # PH makes way for Bersatu
BERSATU_V_PH = {"N14", "N15", "N16"}
STRAIGHT = {"N02", "N03", "N05", "N09", "N10", "N18", "N21", "N25", "N27", "N04", "N12"}
out["code"] = out.seat.str[:3]
out["bloc_party"] = ["PN" if s in PN else "BN-nonMalay" if s in MCA_MIC else "BN" for s in out.code]
out["opp_party"] = ["Bersatu" if s in NO_PH else "PH" for s in out.code]
out["bersatu_splits_ph"] = out.code.isin(BERSATU_V_PH).astype(int)
out["third_party"] = (~out.code.isin(STRAIGHT)).astype(int)
assert (out.bloc_party == "PN").sum() == 5 and out.opp_party.eq("PH").sum() == 24 and out.third_party.sum() == 17

# 2021 PH residual against ethnicity: the seat-specific signal the model carries forward
t = out[["bn21", "ph21", "pn21", "oth21"]].sum(axis=1)
y = out.ph21 / t; X = out[["M", "C", "I"]].values
b = np.linalg.lstsq(X, y, rcond=None)[0]
out["res21"] = y - X @ b
print(f"2021 PH share ~ M,C,I: M {b[0]:.3f} C {b[1]:.3f} I {b[2]:.3f}; RMSE {np.sqrt((out.res21**2).mean()):.3f}; R2 {1-(out.res21**2).sum()/((y-y.mean())**2).sum():.2f}")
out.drop(columns=["seat"]).assign(seat=out.seat).to_csv("melaka_inputs.csv", index=False)

# GE15 by parliament as a cross-check
k = pd.read_csv(D + "candidates_ge15.csv"); k = k[k.state == "Melaka"].copy()
k["side"] = k.party.map(lambda s: "PH" if ("PAKATAN" in s or "MUDA" in s) else "BN" if "BARISAN" in s else "PN" if "PERIKATAN" in s else "OTH")
g = k.pivot_table(index="parlimen", columns="side", values="votes", aggfunc="sum").fillna(0).astype(int)
g["M"] = out.groupby("parlimen").apply(lambda d: np.average(d.M, weights=d.roll22), include_groups=False)
g["C"] = out.groupby("parlimen").apply(lambda d: np.average(d.C, weights=d.roll22), include_groups=False)
g["I"] = 1 - g.M - g.C
g.to_csv("melaka_ge15_parliament.csv")
print(g.round(3)); s = g[["BN", "PH", "PN", "OTH"]].sum(); print("GE15 statewide %", (s / s.sum() * 100).round(1).to_dict())
yg = g.PH / g[["BN", "PH", "PN", "OTH"]].sum(axis=1)
bg = np.linalg.lstsq(g[["M", "C", "I"]].values, yg, rcond=None)[0]; print("GE15 PH fit M,C,I", bg.round(3))

# Seat-level error size from 2023 two-bloc state contests (PH+BN v PN), ethnicity only, by state
p["code"] = p.dun.str[:4]; c["code"] = c.dun.str[:4]
rows = []
for st in ["Negeri Sembilan", "Selangor", "Pulau Pinang", "Kedah", "Kelantan", "Terengganu"]:
    pp = p[p.state == st]; tot = pp.groupby("code").votes.sum()
    pn = pp[pp.acronym.isin(["PN", "PAS"])].groupby("code").votes.sum()
    cc = c[c.state == st].set_index("code"); a, b_, d = weights(cc)
    X = np.c_[a, b_, d]; yy = (pn / tot).reindex(cc.index).fillna(0).values
    e = yy - X @ np.linalg.lstsq(X, yy, rcond=None)[0]
    rows.append((st, len(cc), round(float(np.sqrt((e**2).mean())), 3), round(float(np.quantile(abs(e), .9)), 3)))
print(pd.DataFrame(rows, columns=["state", "seats", "rmse", "abs_err_p90"]).to_string(index=False))

ns = c[c.state == "Negeri Sembilan"].copy(); ns["M"], ns["C"], ns["I"] = weights(ns)
ns[["dun", "parlimen", "M", "C", "I"]].to_csv("ns_inputs.csv", index=False)
print(out[["code", "M", "C", "I", "roll22", "bloc_party", "opp_party", "third_party", "res21"]].round(3).to_string())
print("Malay-majority seats:", int((out.M >= .5).sum()), "(The Edge reports 23); roll-weighted Malay share", round(float(np.average(out.M, weights=out.roll22)), 3))
