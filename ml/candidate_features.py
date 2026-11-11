"""
Candidate profile features: incumbency.

ph_inc     the PH-side candidate won this seat at the previous election (any party)
rival_inc  a non-PH-side candidate won this seat at the previous election
cand_known 1 where candidate names exist for this election and the previous one, else 0 (features set to 0)

Coverage: GE13, GE14, GE15 parliament seats (previous GE winners in the data). Not available for GE12, the 2023
state elections, Melaka 2021, Johor 2026 or Negeri Sembilan 2026, because their previous-election or current
candidate names are missing. Age, sex and ethnicity exist for past elections but not for Melaka 2026, so they are unused.
"""
import re
import sys
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "../data/raw/"
PEN = ["Perlis", "Kedah", "Kelantan", "Terengganu", "Pulau Pinang", "Perak", "Pahang", "Selangor",
       "W.P. Kuala Lumpur", "W.P. Putrajaya", "Negeri Sembilan", "Melaka", "Johor"]
STOP = {"BIN", "BINTI", "BT", "A/L", "A/P", "AL", "AP", "DATUK", "DATO", "DATO'", "SERI", "SRI", "DR", "TAN", "HAJI", "HJ", "HAJAH", "IR",
        "WIRA", "USTAZ", "CIKGU", "MEJAR", "KAPTEN", "(B)", "PROF", "PUAN", "ENCIK", "MOHD", "MOHAMAD", "MOHAMMAD", "MUHAMMAD", "MUHAMAD", "ABDUL", "AB", "ABD"}


def toks(name):
    s = re.sub(r"[().,/@'\-]", " ", str(name).upper())
    return {t for t in s.split() if len(t) >= 3 and t not in STOP}


def same_person(a, b):
    ta, tb = toks(a), toks(b)
    o = ta & tb
    return len(o) >= 2 or (len(o) == 1 and min(len(ta), len(tb)) == 1)


def lineage(party, ge):
    if ge in (12, 13):
        return any(q in party for q in ["KEADILAN", "PKR", "DAP", "TINDAKAN DEMOKRATIK", "ISLAM SE MALAYSIA", "PAS)"]) or "ROCKET" in party
    if ge == 14:
        return any(q in party for q in ["KEADILAN", "PKR", "DAP", "AMANAH", "PAKATAN"])
    return "PAKATAN" in party or "MUDA" in party


rows, audit = [], []
for ge in (13, 14, 15):
    cur = pd.read_csv(D + f"candidates_ge{ge}.csv")
    prev = pd.read_csv(D + f"candidates_ge{ge-1}.csv")
    cur, prev = cur[cur.state.isin(PEN)], prev[prev.state.isin(PEN)]
    winners = prev[prev.result == 1].set_index("parlimen").name
    for (st, par), d in cur.groupby(["state", "parlimen"]):
        if par not in winners.index:
            rows.append(dict(election=f"GE{ge}", state=st, seat=par, ph_inc=0, rival_inc=0, cand_known=0))
            continue
        w = winners.loc[par]
        side = d.party.map(lambda q: lineage(str(q), ge))
        match = d.name.map(lambda n: same_person(n, w))
        rows.append(dict(election=f"GE{ge}", state=st, seat=par, ph_inc=int((match & side).any()), rival_inc=int((match & ~side).any()), cand_known=1))
        audit.append((ge, int(match.sum())))
f = pd.DataFrame(rows)
a = pd.DataFrame(audit, columns=["ge", "matches"])
print("Previous winner found re-contesting, share of seats:", a.groupby("ge").matches.apply(lambda s: round(float((s >= 1).mean()), 2)).to_dict(),
      "| seats with 2+ matches (should be ~0):", int((a.matches >= 2).sum()))
print("Seat names unmatched to previous election:", f[f.cand_known == 0].groupby("election").size().to_dict())
print(f.groupby("election")[["ph_inc", "rival_inc"]].mean().round(2).to_string())

# Melaka 2026: The Star's candidate list and 2021 winners, with incumbency checked by hand
c = pd.read_csv("../data/raw/melaka_2026_candidates.csv")
PH_INC = {"N16", "N17", "N19", "N20", "N22"}
RIVAL_INC = {"N01", "N02", "N03", "N08", "N10", "N12", "N14", "N21", "N23", "N24", "N25", "N27"}
got = c[c.won_this_seat_2021 == "Yes"]
assert set(got[got.side == "PH"].seat_code) == PH_INC and set(got[got.side != "PH"].seat_code) == RIVAL_INC
m = pd.DataFrame({"seat_code": sorted(c.seat_code.unique())})
m["ph_inc"] = m.seat_code.isin(PH_INC).astype(int)
m["rival_inc"] = m.seat_code.isin(RIVAL_INC).astype(int)
m["cand_known"] = 1
f.to_csv("candidate_features.csv", index=False)
m.to_csv("melaka_2026_candidate_features.csv", index=False)
print(f"Melaka 2026: PH-side incumbents {m.ph_inc.sum()}, rival incumbents {m.rival_inc.sum()} (Taboh Naning unconfirmed, set to 0)")
