"""
Build the machine learning training table: one row per seat per election.

Johor N16 fix: the source formatting for this seat was garbled. Swapping PH and PN makes the state totals match exactly.

Elections included (everything reachable from this workspace):
  GE12 2008, GE13 2013, GE14 2018, GE15 2022 parliament seats, Peninsular (Thevesh/analysis-election-msia)
  2023 state elections, 6 states (same repo)
  Melaka 2021 (Malay Mail), Johor 2026 and Negeri Sembilan 2026 (FMT, checked against ElectionData.MY)

Targets:
  ph_share    PH-side votes / valid votes
  ph_margin   (PH-side votes - best other candidate) / valid votes. Above 0 means PH-side wins.
Seat features describe 2020 census and 2022 voter roll geography, so GE12/GE13 rows carry boundary noise.
"""
import re
import sys
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "../data/raw/"
PEN = ["Perlis", "Kedah", "Kelantan", "Terengganu", "Pulau Pinang", "Perak", "Pahang", "Selangor",
       "W.P. Kuala Lumpur", "W.P. Putrajaya", "Negeri Sembilan", "Melaka", "Johor"]

NS26 = """N1|BN 5726|PH 5038
N2|BN 6312|PH 2593|Bersatu 367
N3|BN 11273|PH 2807|Bersatu 317
N4|PN 5310|PH 3993|Bersatu 549
N5|PN 16608|PH 4493|Bersatu 736
N6|BN 15197|PH 1495|Bersatu 590
N7|BN 6854|PH 2372|Bersatu 2191|POAM 179
N8|PH 9995|BN 6688
N9|BN 15960|PH 5966|Bersatu 349
N10|PH 15797|BN 9860|Bersatu 718|Berjasa 5844|Ind 167
N11|PH 13064|PN 2011
N12|PH 5249|BN 3366|Bersatu 514
N13|PN 15052|PH 10639|Bersatu 548
N14|PN 9934|PH 5965|Bersatu 267
N15|BN 6907|PH 2816|Bersatu 506
N16|BN 5858|PH 1535|Bersatu 363
N17|BN 5034|PH 1877|Bersatu 432
N18|BN 6830|PH 6100
N19|BN 6663|PH 2280
N20|BN 14209|PH 8930|Bersatu 1985
N21|PH 24096|PN 8889
N22|PH 7896|BN 4921|PSM 400|Bersatu 160
N23|PH 15758|PN 3655|Bersatu 786
N24|PH 14171|BN 8470|Bersatu 327
N25|PN 32004|PH 15045|Bersatu 2205
N26|BN 17160|PH 3397
N27|BN 19050|PH 7032
N28|BN 10177|PH 2484|Bersatu 290
N29|PH 6621|BN 4092
N30|PH 11905|PN 6188|Ind 568
N31|PN 14603|PH 4466|Bersatu 536
N32|BN 9139|PH 6163|Bersatu 391
N33|PH 6702|BN 5367|Bersatu 618|Ind 529|Ind 73
N34|PN 16153|PH 3529|Bersatu 1012
N35|BN 12175|PH 4782
N36|BN 9779|PH 9335"""
NS26_BALLOTS = [10919, 9398, 14625, 9979, 22118, 17455, 11869, 16883, 22548, 32753, 15278, 9208, 26433, 16316, 10320, 7845, 7450, 13057,
                9062, 25379, 33352, 13612, 20410, 23226, 49785, 20735, 26381, 13084, 10837, 18905, 20084, 15934, 13427, 20942, 17162, 19313]

JH26 = """N1|BN 14054|PH 5454
N2|BN 12522|PH 11609|PN 2907
N3|BN 14506|PH 6126|PN 663
N4|BN 11893|PH 8055|PN 3545
N5|BN 8199|PH 4805|PN 1412|Ind 164
N6|BN 10230|PH 5967
N7|BN 16386|PH 4667|PN 5625
N8|BN 14220|PH 6620|PN 3872
N9|BN 13427|PN 1888|PH 6693
N10|BN 14010|PH 10828
N11|BN 17213|PH 7807|PN 3656
N12|PH 13917|BN 7805
N13|PH 12022|Muda 1467|BN 11852|PN 3962
N14|BN 9174|PH 5564|PN 1896|Bersama 138|Ind 586
N15|BN 10570|PH 8427|Muda 2495|PN 5658
N16|BN 13908|PH 4982|PN 3980
N17|BN 23206|PH 7543|PN 3906
N18|BN 20090|PH 2224|PN 4276
N19|BN 13630|PH 9027
N20|BN 17374|PH 2205|PN 2695
N21|BN 19665|PH 12045
N22|BN 19752|PH 6176|PN 2617
N23|PH 24522|BN 20385
N24|BN 16797|PH 8881|PN 2058
N25|BN 14826|PH 4009|PN 1739
N26|BN 20382|PH 5007
N27|BN 11579|PH 3667|PN 1993
N28|PH 23768|BN 19555
N29|BN 30398|PH 13753|Bersama 1546
N30|BN 11181|PH 4982|PN 571|Ind 105
N31|BN 15251|PH 3238|PN 2771
N32|BN 9529|PH 2552|PN 5984|POAM 394
N33|BN 19170|PH 2623|PN 3912
N34|BN 22823|PH 3875|PN 3115
N35|BN 15931|PH 3485|PN 1853
N36|BN 18790|PH 693|PN 2577
N37|BN 19038|PH 2694|PN 2097
N38|BN 19213|PH 747|PN 3437
N39|BN 17473|PH 1831
N40|BN 49965|PH 21710|PN 9225|Bersama 2229
N41|PH 41821|BN 36077|Muda 5887|Bersama 2332|Ind 227
N42|BN 35971|PH 28703|Bersama 2051|Ind 195
N43|BN 51274|PH 21769|PN 2972|Bersama 3147
N44|BN 33882|PH 13600|Bersama 2737
N45|PH 17560|BN 16937|PN 1238|Bersama 1372
N46|BN 33468|PH 31857|Bersama 2996
N47|BN 28146|PH 13193|Bersama 1817
N48|PH 39821|BN 24541|PSM 964|Bersama 2471
N49|BN 52892|PH 31686|PN 3249|Bersama 2691
N50|BN 21870|PH 9149|PN 741|Bersama 792
N51|BN 16899|PH 16725|Muda 387|Bersama 821|Ind 599
N52|PH 24007|BN 20412|Bersama 1676
N53|BN 18492|PH 2791
N54|BN 23376|PH 9786
N55|BN 19951|PH 7670
N56|BN 18399|PH 7045"""
JH26_BALLOTS = [19771, 27374, 21612, 23802, 14785, 16486, 26988, 24936, 22244, 25177, 28959, 21963, 29645, 17555, 27565, 23082, 35098, 26869, 22925, 22516,
                31983, 28846, 45497, 28172, 20828, 25710, 17479, 43919, 46143, 17141, 21521, 18744, 26147, 30223, 21537, 22344, 24126, 23633, 19649, 84244,
                87046, 67676, 80108, 50749, 37524, 69053, 43695, 68640, 91607, 32940, 35888, 46575, 21564, 33522, 28065, 25778]
# Majorities published by ElectionData.MY, an independent check on the FMT vote figures
NS26_MAJ = [688, 3719, 8466, 1317, 12115, 13702, 4482, 3307, 9994, 5937, 11053, 1883, 4413, 3969, 4091, 4323, 3157, 730, 4383, 5279, 15207, 2975, 12103, 5701,
            16959, 13763, 12018, 7693, 2529, 5717, 10137, 2976, 1335, 12624, 7393, 444]
JH26_MAJ = [8600, 913, 8380, 3838, 3394, 4263, 10761, 7600, 6734, 3182, 9406, 6112, 170, 3610, 2143, 8926, 15663, 15814, 4603, 14679, 7620, 13576, 4137, 7916, 10817, 15375,
            7912, 4213, 16645, 6199, 12013, 3545, 15258, 18948, 12446, 16213, 16344, 15776, 15642, 28255, 5744, 7268, 29505, 20282, 623, 1611, 14953, 15280, 21206, 12721, 174,
            3595, 15701, 13590, 12281, 11354]


def parse(txt):
    out = {}
    for line in txt.strip().splitlines():
        code, *cands = line.split("|")
        out["N.%02d" % int(code[1:])] = [(c.rsplit(" ", 1)[0], int(c.rsplit(" ", 1)[1])) for c in cands]
    return out


def lg(p):
    return np.log(p / (1 - p))


def il(x):
    return np.exp(x) / (1 + np.exp(x))


# Same census-to-voter conversion as prep_data.py, fitted on reported Melaka voter rolls
CH_A, CH_B, IN_F = 0.625, 1.045, 1.13


def eth(df):
    ch = il(CH_A + CH_B * lg(np.clip(df.ethnicity_proportion_chinese / 100, .005, .99)))
    i = np.minimum(np.clip(df.ethnicity_proportion_indian / 100 * IN_F, 0, .4), (1 - ch) * .6)
    return 1 - ch - i, ch, i


def geo_features(census, roll, key):
    g = census.copy()
    for col in ["area_km2", "population_total", "income_median", "poverty_incidence", "gini", "labour_unemployment_rate", "age_proportion_0_14",
                "age_proportion_65_above", "household_size_avg", "ethnicity_proportion_chinese", "ethnicity_proportion_indian"]:
        g[col] = pd.to_numeric(g[col].astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
    g["M"], g["C"], g["I"] = eth(g)
    g["log_density"] = np.log((g.population_total / g.area_km2.clip(lower=1)).clip(lower=1))
    g["log_income"] = np.log(g.income_median)
    g["poverty"] = g.poverty_incidence
    g["gini"] = g.gini
    g["unemp"] = g.labour_unemployment_rate
    g["age_0_14"] = g.age_proportion_0_14
    g["age_65"] = g.age_proportion_65_above
    g["hh_size"] = g.household_size_avg
    r = roll.groupby(key).agg(total=("total", "sum"), young=("young", "sum"), ge14=("total_ge14", "sum")).reset_index()
    g = g.merge(r, on=key, how="left")
    g["young_share"] = g.young / g.total
    g["log_roll"] = np.log(g.total)
    g["pop_per_voter"] = g.population_total / g.total
    g["roll_growth"] = g.total / g.ge14
    return g


FEATS = ["M", "C", "I", "log_density", "log_income", "poverty", "gini", "unemp", "age_0_14", "age_65", "hh_size", "young_share", "log_roll", "pop_per_voter", "roll_growth"]

cd = pd.read_csv(D + "census_dun.csv")
cp = pd.read_csv(D + "census_parlimen.csv")
v = pd.read_csv(D + "voters_ge15.csv")
v["young"] = v[["male_18_20", "female_18_20", "male_21_29", "female_21_29"]].sum(axis=1)
gd = geo_features(cd, v, ["state", "dun"])
gp = geo_features(cp, v, ["state", "parlimen"])

rows = []


def add(election, regime, year, level, state, seat, ph_votes, others, extra=None):
    """others: list of (party, votes). ph_votes is the PH-side candidate(s)' votes."""
    valid = ph_votes + sum(x[1] for x in others)
    best = max([x[1] for x in others], default=0)
    r = dict(election=election, regime=regime, year=year, level=level, state=state, seat=seat, valid=valid,
             ph_votes=ph_votes, ph_share=ph_votes / valid, ph_margin=(ph_votes - best) / valid, n_cand=1 + len(others))
    r.update(extra or {})
    rows.append(r)


# ---------- Negeri Sembilan 2026 and Johor 2026, with cross-checks ----------
ns, jh = parse(NS26), parse(JH26)
assert len(ns) == 36 and len(jh) == 56
for name, data, maj in [("NS 2026", ns, NS26_MAJ), ("Johor 2026", jh, JH26_MAJ)]:
    bad = []
    for (k, cands), m in zip(data.items(), maj):
        vs = sorted((c[1] for c in cands), reverse=True)
        if vs[0] - vs[1] != m:
            bad.append((k, vs[0] - vs[1], m))
    print(f"{name}: top-two gap matches ElectionData.MY majority in {len(data) - len(bad)}/{len(data)} seats", bad)
for name, data, ballots in [("NS 2026", ns, NS26_BALLOTS), ("Johor 2026", jh, JH26_BALLOTS)]:
    valid = np.array([sum(c[1] for c in x) for x in data.values()])
    rej = 1 - valid / np.array(ballots)
    print(f"{name}: valid votes v ballots, implied rejected {rej.mean():.2%} (min {rej.min():.2%}, max {rej.max():.2%})")
tot = {}
for cands in jh.values():
    for p, q in cands:
        tot[p] = tot.get(p, 0) + q
print("Johor party totals:", tot, "| published BN 1,118,559 PH 611,983 PN 102,090")
tot = {}
for cands in ns.values():
    for p, q in cands:
        tot[p] = tot.get(p, 0) + q
s = sum(tot.values())
print("NS shares:", {k: round(q / s * 100, 1) for k, q in tot.items()}, "| published PH 39.7, Bersatu 2.7")
print("NS seats:", pd.Series([max(c, key=lambda x: x[1])[0] for c in ns.values()]).value_counts().to_dict(), "| Johor:", pd.Series([max(c, key=lambda x: x[1])[0] for c in jh.values()]).value_counts().to_dict())

for label, state, data, regime in [("NS 2026", "Negeri Sembilan", ns, "bn_pn_pact"), ("Johor 2026", "Johor", jh, "bn_dominant")]:
    g = gd[gd.state == state].assign(k=lambda d: d.dun.str[:4]).set_index("k")
    for k, cands in data.items():
        ph = sum(q for p, q in cands if p == "PH")
        add(label, regime, 2026, "dun", state, g.loc[k, "dun"], ph, [c for c in cands if c[0] != "PH"],
            {"bloc_is_pn": int(any(c[0] == "PN" for c in cands) and not any(c[0] == "BN" for c in cands))})

# ---------- Melaka 2021 ----------
m21 = pd.read_csv("../data/raw/melaka_2021_results.csv")
g = gd[gd.state == "Melaka"].assign(k=lambda d: "N" + d.dun.str[2:4]).set_index("k")
for r in m21.itertuples():
    add("Melaka 2021", "three_way", 2021, "dun", "Melaka", g.loc[r.seat[:3], "dun"], r.ph21, [("BN", r.bn21), ("PN", r.pn21), ("OTH", r.oth21)])

# ---------- 2023 state elections: PH and BN together against PN, so the target here is the PH+BN candidate ----------
p = pd.read_csv(D + "candidates_prn15.csv")
for (st, dun), d in p.groupby(["state", "dun"]):
    ally = d[d.acronym.isin(["PH", "BN"])].votes.sum()
    add(f"{st} 2023", "ph_bn_pact", 2023, "dun", st, dun, ally, [(a, b) for a, b in zip(d[~d.acronym.isin(["PH", "BN"])].acronym, d[~d.acronym.isin(["PH", "BN"])].votes)])


# ---------- General elections: PH-lineage candidate ----------
def lineage(party, ge):
    if ge in (12, 13):
        return any(q in party for q in ["KEADILAN", "PKR", "DAP", "TINDAKAN DEMOKRATIK", "ISLAM SE MALAYSIA", "PAS)"]) or "ROCKET" in party
    if ge == 14:
        return any(q in party for q in ["KEADILAN", "PKR", "DAP", "AMANAH", "PAKATAN"])
    return "PAKATAN" in party or "MUDA" in party


for ge, regime, yr in [(12, "pr_v_bn", 2008), (13, "pr_v_bn", 2013), (14, "three_way_pas", 2018), (15, "three_way", 2022)]:
    k = pd.read_csv(D + f"candidates_ge{ge}.csv")
    k = k[k.state.isin(PEN)]
    for (st, par), d in k.groupby(["state", "parlimen"]):
        side = d.party.map(lambda q: lineage(str(q), ge))
        if not side.any() or d.votes.isna().any():
            continue
        add(f"GE{ge}", regime, yr, "parlimen", st, par, d[side].votes.sum(), list(zip(d[~side].party, d[~side].votes)))

t = pd.DataFrame(rows)
t["bloc_is_pn"] = t.get("bloc_is_pn", 0)
t["bloc_is_pn"] = t.bloc_is_pn.fillna(0).astype(int)
fd = t[t.level == "dun"].merge(gd[["state", "dun"] + FEATS].rename(columns={"dun": "seat"}), on=["state", "seat"], how="left")
fp = t[t.level == "parlimen"].merge(gp[["state", "parlimen"] + FEATS].rename(columns={"parlimen": "seat"}), on=["state", "seat"], how="left")
t = pd.concat([fd, fp], ignore_index=True)
print("\nUnmatched feature rows by election:", t[t.M.isna()].groupby("election").size().to_dict())
t = t.dropna(subset=["M"])
t["is_state"] = (t.level == "dun").astype(int)
t.to_csv("training_data.csv", index=False)
print(t.groupby(["election", "regime"]).agg(seats=("seat", "size"), ph_share=("ph_votes", "sum"), valid=("valid", "sum"), ph_wins=("ph_margin", lambda x: int((x > 0).sum()))).assign(ph_share=lambda d: (d.ph_share / d.valid).round(3)).drop(columns="valid").to_string())
print("Total rows", len(t), "| null features", int(t[FEATS].isna().sum().sum()))
print(t[FEATS].isna().sum()[lambda s: s > 0].to_dict())

# Melaka 2026 prediction rows
inp = pd.read_csv("../simulation/melaka_inputs.csv")
inp["k"] = inp.seat.str[:3]
mg = gd[gd.state == "Melaka"].assign(k=lambda d: "N" + d.dun.str[2:4])
ms = mg.merge(inp[["k", "seat", "bloc_party", "opp_party", "third_party", "bersatu_splits_ph", "M", "C", "I"]], on="k", suffixes=("_census", ""))
ms["bloc_is_pn"] = (ms.bloc_party == "PN").astype(int)
CONTEST = {"N01": 3, "N02": 2, "N03": 2, "N04": 2, "N05": 2, "N06": 3, "N07": 4, "N08": 3, "N09": 2, "N10": 2, "N11": 3, "N12": 2, "N13": 3, "N14": 4, "N15": 4, "N16": 4, "N17": 4,
           "N18": 2, "N19": 3, "N20": 3, "N21": 2, "N22": 3, "N23": 3, "N24": 4, "N25": 2, "N26": 3, "N27": 2, "N28": 3}
ms["n_cand"] = ms.k.map(CONTEST)
assert sum(CONTEST.values()) == 79
ms["regime"], ms["is_state"], ms["election"] = "bn_pn_pact", 1, "Melaka 2026"
ms[["election", "regime", "is_state", "seat", "k", "dun", "bloc_party", "opp_party", "bloc_is_pn", "n_cand"] + FEATS].to_csv("melaka_2026_rows.csv", index=False)
print("Melaka 2026 rows", len(ms), "candidates", int(ms.n_cand.sum()))
