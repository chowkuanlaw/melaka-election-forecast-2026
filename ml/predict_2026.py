"""Final machine learning forecast for Melaka 2026: ensemble trained on all reachable elections, with ranges measured on held-out elections."""
import runpy, io, contextlib, warnings
import numpy as np, pandas as pd
from scipy.stats import norm, pearsonr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
t = pd.read_csv("training_data.csv")
t["era"] = t.regime.replace({"bn_pn_pact": "ph_alone", "bn_dominant": "ph_alone"})
GEO = ["M", "C", "I", "log_density", "log_income", "poverty", "gini", "unemp", "age_0_14", "age_65", "hh_size", "young_share", "log_roll", "pop_per_voter", "roll_growth"]
ERAS = ["ph_alone", "three_way", "three_way_pas", "pr_v_bn", "ph_bn_pact"]
def design(df):
    X = df[GEO + ["n_cand", "is_state", "bloc_is_pn"]].astype(float).copy()
    for e in ERAS:
        f = (df.era == e).astype(float).values
        X["era_" + e] = f; X["M_" + e] = f * df.M.values; X["C_" + e] = f * df.C.values
    return X
def ens_fit(tr):
    Xa = design(tr); ms = [make_pipeline(StandardScaler(), Ridge(alpha=5.0)), RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=.5, random_state=0, n_jobs=-1),
          HistGradientBoostingRegressor(max_depth=3, learning_rate=.04, max_iter=300, min_samples_leaf=8, l2_regularization=1., random_state=0)]
    for m in ms: m.fit(Xa, tr.ph_margin)
    return ms
def ens_pred(ms, df):
    return np.mean([m.predict(design(df)) for m in ms], axis=0)

# ---------- Held-out errors ----------
fold = {}
for hold in ["NS 2026", "Johor 2026", "Melaka 2021"]:
    tr = t[t.election != hold].copy(); te = t[t.election == hold].copy()
    if hold == "Melaka 2021":
        tr = tr[tr.year < 2021].copy(); tr["era"] = "three_way_pas"; te["era"] = "three_way_pas"
    p = ens_pred(ens_fit(tr), te); fold[hold] = (p, te)
    y = te.ph_margin.values; off = (p - y).mean()
    print(f"{hold}: statewide bias {off*100:+.1f} margin pts, seat error after removing it {np.sqrt(((p-off-y)**2).mean())*100:.1f} (RMS), MAE {abs(p-off-y).mean()*100:.1f}, r {pearsonr(p,y)[0]:.2f}, correct raw {((p>0)==(y>0)).sum()}/{len(y)}, geo {((p-off>0)==(y>0)).sum()}/{len(y)}, PH seats raw {(p>0).sum()} geo {(p-off>0).sum()} actual {(y>0).sum()}")
    te = te.assign(pred=p); miss = te[(te.pred > 0) != (te.ph_margin > 0)]
    if hold == "NS 2026": print("   NS misses:", [(a[5:], round(b*100), round(c*100)) for a, b, c in zip(miss.seat, miss.pred, miss.ph_margin)])
offs = np.array([(p - f.ph_margin.values).mean() for p, f in fold.values()])
res = np.concatenate([(p - f.ph_margin.values) - (p - f.ph_margin.values).mean() for p, f in fold.values()])
SD_MOOD = float(np.sqrt((offs**2).mean())); SD_SEAT = float(res.std())
print(f"Measured uncertainty: statewide {SD_MOOD*100:.1f} margin pts, seat {SD_SEAT*100:.1f} margin pts")

# Coverage: each fold's seat range uses error sizes measured only from the other folds
rng = np.random.default_rng(5)
print("\nCoverage check, 90% PH seat range using only the other folds' error sizes")
for hold, (p, f) in fold.items():
    o = [k for k in fold if k != hold]
    sm = np.sqrt(np.mean([(fold[k][0] - fold[k][1].ph_margin.values).mean()**2 for k in o]))
    ss = np.concatenate([(fold[k][0] - fold[k][1].ph_margin.values) - (fold[k][0] - fold[k][1].ph_margin.values).mean() for k in o]).std()
    sim = p[None] + rng.normal(0, sm, (20000, 1)) + rng.normal(0, ss, (20000, len(p)))
    s = (sim > 0).sum(1); lo, hi = np.percentile(s, [5, 95]); a = (f.ph_margin > 0).sum()
    print(f"  {hold}: range {lo:.0f}-{hi:.0f}, actual {a} -> {'inside' if lo <= a <= hi else 'OUTSIDE'}")

# Importance: drop in held-out quality when a feature is shuffled (2026 folds)
print("\nFeature importance, added seat error when shuffled, 2026 folds (margin pts)")
imp = {}
for hold in ["NS 2026", "Johor 2026"]:
    tr = t[t.election != hold]; te = t[t.election == hold]; ms = ens_fit(tr); base = ens_pred(ms, te); y = te.ph_margin.values
    b = abs(base - (base - y).mean() - y).mean()
    for c in GEO + ["n_cand", "bloc_is_pn"]:
        d = []
        for s in range(5):
            x = te.copy(); x[c] = np.random.default_rng(s).permutation(x[c].values); q = ens_pred(ms, x); d.append(abs(q - (q - y).mean() - y).mean() - b)
        imp.setdefault(c, []).append(np.mean(d))
print(pd.Series({k: np.mean(v) * 100 for k, v in imp.items()}).sort_values(ascending=False).round(2).head(8).to_string())

# Simulation v3 on NS 2026, seat by seat
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("../simulation/melaka_2026_model.py", run_name="x")
ns = pd.read_csv("../simulation/ns_inputs.csv"); ns["code"] = ns.dun.str[:4]; ns["bloc_party"], ns["opp_party"] = "BN", "PH"; ns["bersatu_splits_ph"], ns["third_party"], ns["res21"], ns["roll22"] = 0, 1, 0., 1
a = t[t.election == "NS 2026"].set_index("seat").ph_margin.reindex(ns.dun).values
r = g["simulate"](ns, ph_M=.08, ph_M_sd=.015, bloc_C=.09, bloc_C_sd=.02, t_M=.78, t_M_sd=.02, t_C=.62, t_C_sd=.02, third_M=.03, third_C=.02, third_I=.03, rho=0, bloc_I=.26, bloc_I_sd=.03)
sp = -r["margin"]; off = (sp - a).mean()
print(f"\nSimulation v3 on NS 2026 (group inputs tuned on this election): bias {off*100:+.1f}, seat MAE {abs(sp-off-a).mean()*100:.1f}, r {pearsonr(sp,a)[0]:.2f}, correct {((sp>0)==(a>0)).sum()}/36, PH seats {(sp>0).sum()}")
p, f = fold["NS 2026"]; off2 = (p - f.ph_margin.values).mean()
print(f"ML ensemble on NS 2026 (never saw it): bias {off2*100:+.1f}, seat MAE {abs(p-off2-f.ph_margin.values).mean()*100:.1f}, r {pearsonr(p,f.ph_margin)[0]:.2f}, correct {((p>0)==(f.ph_margin>0)).sum()}/36, PH seats {(p>0).sum()}")

# ---------- Melaka 2026 ----------
m = pd.read_csv("melaka_2026_rows.csv"); m["era"] = "ph_alone"
tr_rng = t[GEO].describe().loc[["min", "max"]]
out = {c: int(((m[c] < tr_rng.loc["min", c]) | (m[c] > tr_rng.loc["max", c])).sum()) for c in GEO}
print("\nMelaka rows outside the training range by feature:", {k: v for k, v in out.items() if v})
ms = ens_fit(t); pred = ens_pred(ms, m).copy()
per = {n: q.predict(design(m)) for n, q in zip(["Ridge", "RF", "GBM"], ms)}
ber = (m.opp_party == "Bersatu").values
pred_adj = pred - 0.10 * ber   # PH stands aside in four seats. No training rows exist for this, so the 10-point penalty is an assumption.
print(f"Average predicted margin {pred_adj.mean()*100:+.1f}; PH-side ahead in {(pred_adj>0).sum()} seats")
N = 100000; rng = np.random.default_rng(11)
sim = pred_adj[None] + rng.normal(0, SD_MOOD, (N, 1)) + rng.normal(0, SD_SEAT, (N, 28))
s = (sim > 0).sum(1); opp_seats = s; bloc = 28 - s
lo, hi = np.percentile(bloc, [5, 95]); plo, phi = np.percentile(s, [5, 95])
print(f"ML forecast: BN-PN {np.median(bloc):.0f} [{lo:.0f}-{hi:.0f}], PH side {np.median(s):.0f} [{plo:.0f}-{phi:.0f}], P(BN-PN >=15) {(bloc>=15).mean():.1%}, P(>=19) {(bloc>=19).mean():.1%}")
print("Distribution of BN-PN seats:", {int(k): f"{(bloc==k).mean():.1%}" for k in range(8, 29) if (bloc==k).mean() > .01})
for lab, sdm, sds in [("Statewide error halved", SD_MOOD/2, SD_SEAT), ("Seat error only, no statewide error", 0, SD_SEAT)]:
    x = pred_adj[None] + rng.normal(0, sdm, (N, 1)) + rng.normal(0, sds, (N, 28)); b = 28 - (x > 0).sum(1); l, h = np.percentile(b, [5, 95]); print(f"  {lab}: BN-PN {np.median(b):.0f} [{l:.0f}-{h:.0f}], P>=15 {(b>=15).mean():.1%}, P>=19 {(b>=19).mean():.1%}")
v3 = pd.read_csv("../simulation/melaka_2026_seat_forecast.csv").set_index("seat")
o = m[["seat", "bloc_party", "opp_party", "n_cand"]].copy()
o["ml_margin"] = pred_adj.round(3); o["ml_p_ph_side"] = (sim > 0).mean(0).round(3)
o["sim_margin"] = (-v3.median_margin_bloc_minus_opp.reindex(m.seat).values).round(3); o["sim_p_ph_side"] = v3.p_opposition.reindex(m.seat).values
o["ridge"] = per["Ridge"].round(3); o["rf"] = per["RF"].round(3); o["gbm"] = per["GBM"].round(3)
o = o.sort_values("ml_margin", ascending=False); o.to_csv("melaka_2026_ml_forecast.csv", index=False)
print(o.to_string(index=False))
print(f"\nML v simulation: margin r {pearsonr(o.ml_margin,o.sim_margin)[0]:.2f}, same pick {((o.ml_margin>0)==(o.sim_margin>0)).sum()}/28, mean margin ML {o.ml_margin.mean()*100:+.1f} sim {o.sim_margin.mean()*100:+.1f}")
