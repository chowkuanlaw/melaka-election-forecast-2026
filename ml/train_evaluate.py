"""
Train machine learning seat models and test them on whole elections they never saw.
Target: PH-side margin. Evaluated on Negeri Sembilan 2026, Johor 2026 and Melaka 2021.
'Geography' scores remove the fold's average error, separating which seats do better from how the state votes overall.
"""
import json, warnings
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

t = pd.read_csv("training_data.csv")
t["era"] = t.regime.replace({"bn_pn_pact": "ph_alone", "bn_dominant": "ph_alone"})
GEO = ["M", "C", "I", "log_density", "log_income", "poverty", "gini", "unemp", "age_0_14", "age_65", "hh_size", "young_share", "log_roll", "pop_per_voter", "roll_growth"]
ERAS = ["ph_alone", "three_way", "three_way_pas", "pr_v_bn", "ph_bn_pact"]


def design(df, interact=True):
    X = df[GEO + ["n_cand", "is_state", "bloc_is_pn"]].astype(float).copy()
    for e in ERAS:
        f = (df.era == e).astype(float).values
        X["era_" + e] = f
        if interact:
            X["M_" + e] = f * df.M.values
            X["C_" + e] = f * df.C.values
    return X


def models():
    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=-1),
        "GradientBoost": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.04, max_iter=300, min_samples_leaf=8, l2_regularization=1.0, random_state=0),
    }


def fit_predict(train, test, w2026=1.0):
    Xa, Xb = design(train), design(test)
    w = np.where(train.era == "ph_alone", w2026, 1.0)
    out = {}
    for name, mk in models().items():
        m = mk()
        if name == "Ridge":
            m.fit(Xa, train.ph_margin, ridge__sample_weight=w)
        else:
            m.fit(Xa, train.ph_margin, sample_weight=w)
        out[name] = m.predict(Xb)
    out["Ensemble"] = np.mean(list(out.values()), axis=0)
    return out


def ethnic_only(train, test):
    a = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    a.fit(train[["M", "C", "I"]], train.ph_margin)
    return a.predict(test[["M", "C", "I"]])


def score(pred, test):
    y = test.ph_margin.values
    off = (pred - y).mean()
    return dict(mae=abs(pred - y).mean() * 100, geo_mae=abs(pred - off - y).mean() * 100, bias=off * 100, r=pearsonr(pred, y)[0],
                correct=int(((pred > 0) == (y > 0)).sum()), geo_correct=int(((pred - off > 0) == (y > 0)).sum()), n=len(y),
                ph_seats=int((pred > 0).sum()), ph_seats_geo=int((pred - off > 0).sum()), actual=int((y > 0).sum()))


ALL = t.election.unique().tolist()
GES = {"GE12": 2008, "GE13": 2013, "GE14": 2018, "GE15": 2022}
SE23 = [e for e in ALL if e.endswith("2023")]


def sets(hold):
    other26 = [e for e in ["NS 2026", "Johor 2026"] if e != hold]
    return {
        "A other 2026 state only": other26,
        "B + Melaka 2021, GE15": other26 + ["Melaka 2021", "GE15"],
        "C + GE14, 2023 states": other26 + ["Melaka 2021", "GE15", "GE14"] + SE23,
        "D + GE12, GE13 (all reachable)": other26 + ["Melaka 2021", "GE15", "GE14", "GE13", "GE12"] + SE23,
    }


rows, preds = [], {}
for hold in ["NS 2026", "Johor 2026"]:
    te = t[t.election == hold]
    for sname, els in sets(hold).items():
        tr = t[t.election.isin(els)]
        for wt in ([1.0] if sname.startswith("A") else [1.0, 5.0]):
            res = fit_predict(tr, te, wt)
            res["Ethnicity-only"] = ethnic_only(tr, te)
            for mname, p in res.items():
                rows.append(dict(fold=hold, train=sname, n_train=len(tr), w2026=wt, model=mname, **score(p, te)))
                preds[(hold, sname, wt, mname)] = p
    y = te.ph_margin.values
    rule = np.where(te.M.values < .5, 1, -1)
    print(f"{hold}: under-50%-Malay rule correct {int(((rule > 0) == (y > 0)).sum())}/{len(y)}, PH seats {int((rule > 0).sum())} (actual {int((y > 0).sum())})")
r = pd.DataFrame(rows)
r.to_csv("ml_scores.csv", index=False)
agg = r.groupby(["train", "w2026", "model"]).agg(n_train=("n_train", "mean"), mae=("mae", "mean"), geo_mae=("geo_mae", "mean"), r=("r", "mean"), correct=("correct", "sum"), geo_correct=("geo_correct", "sum")).round(2).reset_index()
print("\nCombined across NS 2026 and Johor 2026 (92 seats)")
print(agg.sort_values(["train", "w2026", "geo_mae"]).to_string(index=False))

# Time-respecting test on the only earlier Melaka election: train only on what existed before Nov 2021
te = t[t.election == "Melaka 2021"]
print("\nMelaka 2021, trained only on earlier elections (no pact-era or later data)")
for lab, els in [("GE14 only", ["GE14"]), ("GE12-GE14", ["GE12", "GE13", "GE14"])]:
    tr = t[t.election.isin(els)].copy()
    te2 = te.copy()
    # three-way era unseen before 2021, so train and test on the same placeholder era
    tr["era"] = "three_way_pas"; te2["era"] = "three_way_pas"
    for mname, p in {**fit_predict(tr, te2), "Ethnicity-only": ethnic_only(tr, te2)}.items():
        s = score(p, te2)
        print(f"  {lab:<10} {mname:<15} MAE {s['mae']:.1f} geo {s['geo_mae']:.1f} bias {s['bias']:+.1f} r {s['r']:.2f} correct {s['correct']}/28 geo {s['geo_correct']}/28 PH seats {s['ph_seats']} (5)")
    print(f"  under-50%-Malay rule 25/28 for reference")
