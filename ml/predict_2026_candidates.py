"""
Version 4 ML forecast: adds candidate incumbency features (from candidate_features.py) to the version 3 ensemble.

Test 1: hold out each general election that has candidate features (GE13, GE14, GE15) and compare with and without them.
Test 2: the same state folds as version 3 (NS 2026, Johor 2026, Melaka 2021 trained on earlier data only).
Then: forecast Melaka 2026, with error sizes re-measured from the state folds as in version 3.
Run from this folder after build_training_data.py and candidate_features.py.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

t = pd.read_csv("training_data.csv")
t["era"] = t.regime.replace({"bn_pn_pact": "ph_alone", "bn_dominant": "ph_alone"})
cf = pd.read_csv("candidate_features.csv")
t = t.merge(cf, on=["election", "state", "seat"], how="left")
for c in ["ph_inc", "rival_inc", "cand_known"]:
    t[c] = t[c].fillna(0).astype(int)
GEO = ["M", "C", "I", "log_density", "log_income", "poverty", "gini", "unemp", "age_0_14", "age_65", "hh_size", "young_share", "log_roll", "pop_per_voter", "roll_growth"]
ERAS = ["ph_alone", "three_way", "three_way_pas", "pr_v_bn", "ph_bn_pact"]
CAND = ["ph_inc", "rival_inc", "cand_known"]
print("Rows with candidate features:", t.groupby("election").cand_known.sum()[lambda s: s > 0].to_dict())


def design(df, cand):
    X = df[GEO + ["n_cand", "is_state", "bloc_is_pn"] + (CAND if cand else [])].astype(float).copy()
    for e in ERAS:
        f = (df.era == e).astype(float).values
        X["era_" + e] = f
        X["M_" + e] = f * df.M.values
        X["C_" + e] = f * df.C.values
    return X


def fit(tr, cand):
    X = design(tr, cand)
    ms = [make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
          RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=.5, random_state=0, n_jobs=-1),
          HistGradientBoostingRegressor(max_depth=3, learning_rate=.04, max_iter=300, min_samples_leaf=8, l2_regularization=1., random_state=0)]
    for m in ms:
        m.fit(X, tr.ph_margin)
    return ms


def pred(ms, df, cand):
    return np.mean([m.predict(design(df, cand)) for m in ms], axis=0)


def score(p, y):
    off = (p - y).mean()
    return dict(bias=off * 100, geo_mae=abs(p - off - y).mean() * 100, r=pearsonr(p, y)[0],
                correct=int(((p > 0) == (y > 0)).sum()), geo_correct=int(((p - off > 0) == (y > 0)).sum()), n=len(y))


# ---------- Test 1: general elections with candidate features ----------
print("\nTest 1: held-out general elections (margin points; geo = after removing the statewide bias)")
rows = []
for hold in ["GE13", "GE14", "GE15"]:
    tr, te = t[t.election != hold], t[t.election == hold]
    y = te.ph_margin.values
    res = {}
    for cand in (False, True):
        p = pred(fit(tr, cand), te, cand)
        s = score(p, y); res[cand] = p
        rows.append(dict(fold=hold, cand=cand, **s))
    # Where does the base model go wrong? Mean error (actual minus predicted, bias removed) by incumbency group
    p0 = res[False]; e = (y - (p0 - (p0 - y).mean())) * 100
    g = pd.DataFrame({"e": e, "grp": np.select([te.ph_inc == 1, te.rival_inc == 1], ["PH-side incumbent", "Rival incumbent"], "Open seat")})
    print(f"  {hold} base-model miss by group (actual minus predicted):", g.groupby("grp").e.agg(lambda s: f"{s.mean():+.1f} (n={len(s)})").to_dict())
r = pd.DataFrame(rows)
print(r.round(2).to_string(index=False))

# ---------- Test 2: state folds, same as version 3 ----------
print("\nTest 2: state folds (candidate features absent in these elections)")
fold = {}
for hold in ["NS 2026", "Johor 2026", "Melaka 2021"]:
    tr, te = t[t.election != hold].copy(), t[t.election == hold].copy()
    if hold == "Melaka 2021":
        tr = tr[tr.year < 2021].copy(); tr["era"] = "three_way_pas"; te["era"] = "three_way_pas"
    y = te.ph_margin.values
    for cand in (False, True):
        p = pred(fit(tr, cand), te, cand)
        s = score(p, y)
        print(f"  {hold:<12} {'with' if cand else 'without'} candidates: correct {s['correct']}/{s['n']}, geo {s['geo_correct']}/{s['n']}, bias {s['bias']:+.1f}, geo MAE {s['geo_mae']:.1f}, r {s['r']:.2f}")
        if cand:
            fold[hold] = (p, y)
offs = np.array([(p - y).mean() for p, y in fold.values()])
SD_MOOD = float(np.sqrt((offs ** 2).mean()))
SD_SEAT = float(np.concatenate([(p - y) - (p - y).mean() for p, y in fold.values()]).std())
print(f"Measured uncertainty: statewide {SD_MOOD*100:.1f}, seat {SD_SEAT*100:.1f} margin pts")

# ---------- Melaka 2026 ----------
m = pd.read_csv("melaka_2026_rows.csv"); m["era"] = "ph_alone"
mc = pd.read_csv("melaka_2026_candidate_features.csv")
m = m.merge(mc, left_on="k", right_on="seat_code", how="left")
assert len(m) == 28 and m.cand_known.eq(1).all()
ber = (m.opp_party == "Bersatu").values
ms = fit(t, True)
p = pred(ms, m, True) - 0.10 * ber
N = 100000; rng = np.random.default_rng(11)


def seats(pp):
    sim = pp[None] + rng.normal(0, SD_MOOD, (N, 1)) + rng.normal(0, SD_SEAT, (N, 28))
    return sim, 28 - (sim > 0).sum(1)


sim, bloc = seats(p)
lo, hi = np.percentile(bloc, [5, 95]); plo, phi = np.percentile(28 - bloc, [5, 95])
print(f"\nML v4 forecast: BN-PN {np.median(bloc):.0f} [{lo:.0f}-{hi:.0f}], PH side {np.median(28-bloc):.0f} [{plo:.0f}-{phi:.0f}], "
      f"P(BN-PN >=15) {(bloc>=15).mean():.1%}, P(>=19) {(bloc>=19).mean():.1%}")
m2 = m.copy(); m2.loc[m2.k == "N05", "rival_inc"] = 1
p2 = pred(ms, m2, True) - 0.10 * ber
_, b2 = seats(p2)
print(f"  If Taboh Naning's BN candidate is the incumbent: BN-PN {np.median(b2):.0f}, P(>=19) {(b2>=19).mean():.1%}, Taboh Naning margin {p[m.k=='N05'][0]*100:+.1f} -> {p2[m.k=='N05'][0]*100:+.1f}")
m0 = m.copy(); m0[["ph_inc", "rival_inc"]] = 0
p0 = pred(ms, m0, True) - 0.10 * ber
print(f"  Average incumbency effect on PH margin in the model: PH incumbent seats {(p-p0)[m.ph_inc==1].mean()*100:+.1f}, rival incumbent seats {(p-p0)[m.rival_inc==1].mean()*100:+.1f}")

v3 = pd.read_csv("melaka_2026_ml_forecast.csv").set_index("seat")
o = m[["seat", "bloc_party", "opp_party", "ph_inc", "rival_inc"]].copy()
o["ml_v4_margin"] = p.round(3)
o["ml_v4_p_ph_side"] = (sim > 0).mean(0).round(3)
o["ml_v3_margin"] = v3.ml_margin.reindex(m.seat).values
o["ml_v3_p_ph_side"] = v3.ml_p_ph_side.reindex(m.seat).values
o["incumbency_effect"] = (p - p0).round(3)
o = o.sort_values("ml_v4_margin", ascending=False)
o.to_csv("melaka_2026_ml_forecast_v4.csv", index=False)
print(o.to_string(index=False))
print(f"\nSame pick as v3 in {((o.ml_v4_margin > 0) == (o.ml_v3_margin > 0)).sum()}/28 seats; expected PH-side seats {o.ml_v4_p_ph_side.sum():.2f} (v3 {o.ml_v3_p_ph_side.sum():.2f})")
