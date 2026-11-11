"""Independent checks on backtest_2021.py: recount scores from the saved seat table, stress the contaminated assumptions, test seat-level skill."""
import runpy, sys, io, contextlib
import numpy as np, pandas as pd
from scipy.stats import binomtest, pearsonr, spearmanr
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    g = runpy.run_path("backtest_2021.py")
simulate, mal, chi, df, win, total = g["simulate"], g["mal"], g["chi"], g["df"], g["actual_win"], g["actual_total"]
share, blind, Y = None, g["blind"], g["actual_share"]
t = pd.read_csv("backtest_2021_seats.csv")
print("Recount from CSV: blind correct", (t.actual == t.blind_pick).sum(), "| loo correct", (t.actual == t.loo_pick).sum(),
      "| actual", t.actual.value_counts().to_dict(), "| blind picks", t.blind_pick.value_counts().to_dict())
print("Blind misses:", t[t.actual != t.blind_pick][["seat", "actual", "blind_pick", "blind_p_actual"]].to_dict("records"))
rule = np.where(df.M.values < .5, 1, 0); pick = blind["probs"].argmax(1)
print("Rule misses:", df.seat[rule != win].tolist())
b = ((pick == win) & (rule != win)).sum(); c = ((pick != win) & (rule == win)).sum()
print(f"Model right/rule wrong {b}, rule right/model wrong {c}, McNemar exact p = {binomtest(b, b + c, .5).pvalue if b + c else 1:.2f}")
eye = np.eye(3)[win]
print("Brier: blind %.3f | rule (hard) %.3f | BN everywhere %.3f | uniform %.3f" % (((blind['probs'] - eye)**2).sum(1).mean(), ((np.eye(3)[rule] - eye)**2).sum(1).mean(), ((np.eye(3)[np.zeros(28, int)] - eye)**2).sum(1).mean(), ((np.full((28, 3), 1/3) - eye)**2).sum(1).mean()))
print("\nSeat-level skill (blind mean share v actual)")
m = blind["share"].mean(0); maj = df.M.values >= .5
for j, q in enumerate(["BN", "PH", "PN"]):
    print(f"  {q}: all 28 r={pearsonr(m[:, j], Y[:, j])[0]:.2f} | 24 Malay-majority r={pearsonr(m[maj, j], Y[maj, j])[0]:.2f}, rank={spearmanr(m[maj, j], Y[maj, j])[0]:.2f}")
mm = np.sort(m, axis=1); am = np.sort(Y, axis=1)
print(f"  Winning margin, 24 Malay-majority: r={pearsonr((m[:,0]-m[:,1:].max(1))[maj], (Y[:,0]-Y[:,1:].max(1))[maj])[0]:.2f}")
e = m - Y
print("  Mean signed error PH (model minus actual), pts: under-50%%-Malay seats %.1f, Malay-majority seats %.1f" % (e[~maj, 1].mean()*100, e[maj, 1].mean()*100))
print("  Mean signed error BN, pts: under-50%%-Malay %.1f, Malay-majority %.1f; PN: %.1f, %.1f" % (e[~maj, 0].mean()*100, e[maj, 0].mean()*100, e[~maj, 2].mean()*100, e[maj, 2].mean()*100))
print("\nStress: the assumptions written with 2021's answer already known")
def line(label, **kw):
    r = simulate(mal, chi, n=15000, **kw); md = np.median(r["seats"], 0); lo, hi = np.percentile(r["seats"][:, 0], [5, 95])
    print(f"  {label:<42} BN {md[0]:.0f} [{lo:.0f}-{hi:.0f}] PH {md[1]:.0f} PN {md[2]:.0f}; correct {(r['probs'].argmax(1) == win).sum()}/28; turnout {r['turnout'].mean():.0%}")
line("As run (turnout 66%)")
line("Turnout 75%, gap kept", t_M=.78, t_C=.67, t_I=.71)
line("Turnout 84% like 2018", t_M=.86, t_C=.80, t_I=.82)
line("Turnout 66%, no Chinese gap", t_M=.66, t_C=.66, t_I=.66)
line("Seat error 7 pts, as Test B measured", seat_sd=.07)
