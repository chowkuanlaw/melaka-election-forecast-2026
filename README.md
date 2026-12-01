# Melaka State Election 2026: Seat Forecast

A personal data science project. It forecasts the 28 seats in the Melaka state election on **14 November 2026** using two methods, and tests both against past elections.

> **This is a model, not a poll.** No Melaka opinion poll was available. The forecast relies on past results, census and voter-roll data, the 2026 line-ups, and stated assumptions. It is not an endorsement of any party or candidate.

**[View the interactive seat map, forecast and results](https://chowkuanlaw.github.io/melaka-election-forecast-2026/)**: the predicted winner in each of the 28 seats, with candidate names, a colour-coded map, plain-language confidence ratings and the actual result. It is a single static page, [`docs/index.html`](docs/index.html), served by GitHub Pages.

## Result vs forecast (polls held 14 November 2026)

The forecast picked the right winner in **all 28 seats**, and the party totals matched the official result exactly.

| | BN | PN | PH | Others |
|---|---|---|---|---|
| Forecast | 21 | 3 | 4 | 0 |
| Result | 21 | 3 | 4 | 0 |

| Measure | Combined | ML | Simulation |
|---|---|---|---|
| Winners correct | 28 of 28 | 28 of 28 | 28 of 28 |
| Brier score (0 is perfect) | 0.005 | 0.010 | 0.002 |
| Upsets expected from the stated chances | 1.1 | 1.5 | 0.7 |

- **Seats to watch:** all went the predicted way, and none was close. Ayer Keroh, the least certain call, went to PH by 5,604 votes; Kesidang, Bukit Katil and Paya Rumput by 6,600 to 9,400.
- **Closest seats were missed:** the two narrowest wins were Machap Jaya (2,236, rated 94%) and Pantai Kundor (2,752, rated 99.9%). Forecast confidence only loosely tracked the size of the win (rank correlation 0.28 with the raw vote majority, which is not adjusted for seat size).
- **Caution:** one election is a small test. No upsets against about one expected happens roughly one time in three by chance.

Seat-by-seat winners and majorities: [`data/raw/melaka_2026_results.csv`](data/raw/melaka_2026_results.csv). They were compiled from news reports (FMT, StartupMelaka, ElectionData.MY, Wikipedia) and may differ by a few votes from the official gazette.

## Forecast (version 4, 11 November 2026)

Version 4 adds candidate incumbency (whether each seat's 2021 winner is standing again) to the machine learning model, and fixes an incumbency error in the simulation.

| | Machine learning | Simulation |
|---|---|---|
| BN-PN seats (90% range) | 24 (20–26) | 24 (22–25) |
| PH + Bersatu seats (90% range) | 4 (2–8) | 4 (3–6) |
| Chance BN-PN wins a majority (15+) | 99.8% | ~100% |
| Chance BN-PN wins two-thirds (19+) | 97.7% | 99.6% |

**Seats to watch (chance the PH side wins):**

| Seat | Machine learning | Simulation |
|---|---|---|
| Kesidang | 81% | 94% |
| Ayer Keroh | 62% | 85% |
| Bukit Katil | 18% | 12% |
| Paya Rumput | 16% | 13% |

The two methods now pick the same winner in all 28 seats. Seat-by-seat figures: [`ml/melaka_2026_ml_forecast_v4.csv`](ml/melaka_2026_ml_forecast_v4.csv) and [`simulation/melaka_2026_seat_forecast.csv`](simulation/melaka_2026_seat_forecast.csv). The full candidate list is in [`data/raw/melaka_2026_candidates.csv`](data/raw/melaka_2026_candidates.csv).

## Method 1: Simulation (`simulation/`)

A Monte Carlo model that runs 40,000 simulations of how Malay, Chinese and Indian voters split in each seat.

- **Seat make-up:** 2020 census, converted to voter shares using voter-roll figures reported for 12 seats.
- **Line-ups:** the actual 2026 contests, including the BN-PN pact (BN 23 seats, PN 5), the 4 seats where PH stands aside for Bersatu, and third parties.
- **Local effects:** half of each seat's 2021 over- or under-performance carries forward.
- **Uncertainty:** statewide shocks shared across seats, plus 7-point seat-level error measured in the 2021 backtest.
- **Key assumption:** Malay support for PH of 8% (published Negeri Sembilan 2026 estimate). Change it in `BASE` at the top of `melaka_2026_model.py`.

| Malay support for PH | BN-PN seats | Chance of two-thirds | Chance of majority |
|---|---|---|---|
| 8% (assumed) | 24 | 99.6% | ~100% |
| 20% | 22 | 97% | ~100% |
| 30% | 18 | 43% | 91% |
| 35% | 15 | 10% | 55% |

## Method 2: Machine learning (`ml/`)

An ensemble of ridge regression, random forest and gradient boosting, predicting the PH side's winning margin in each seat.

- **Training data:** 1,022 seat results from 13 elections, 2008–2026: GE12–GE15 (Peninsular parliament seats), six state elections in 2023, Melaka 2021, Johor 2026 and Negeri Sembilan 2026.
- **Features:** ethnic make-up, density, income, poverty, age, household size, voter-roll size and growth, number of candidates, and the type of contest.
- **Uncertainty:** statewide and seat-level error sizes measured on elections the model was not trained on.
- **Candidate features (version 4):** whether the PH-side candidate or a rival won the seat at the previous election. Learned from GE13–GE15 (494 seats), where the previous winners are known; the other elections lack candidate names, so the feature is marked unknown there.
- **Assumption:** a 10-point penalty in the 4 seats where Bersatu replaces PH, since no training example exists.

## Backtests: how good is it?

Each test uses only data that existed before the election being predicted, except where noted.

| Test | Winners correct | Predicted PH seats | Actual PH seats |
|---|---|---|---|
| ML on Negeri Sembilan 2026 | 33 of 36 | 10 | 11 |
| ML on Johor 2026 | 47 of 56 | 17 | 8 |
| ML on Melaka 2021 (trained on 2008–2018 only) | 21 of 28 | 12 | 5 |
| Simulation on Melaka 2021 (three-way version)\* | 20 of 28 | 9 | 5 |
| Simple rule: PH if under 50% Malay, else BN, on Melaka 2021 | 25 of 28 | 4 | 5 |

\* The simulation's backtest rules were written after the 2021 results were known, so it is not fully blind.

**What this shows:**
- **Good at ranking seats:** the ML model's predicted margins correlate 0.90–0.96 with actual margins.
- **Weak at the statewide mood:** its statewide error was +8 margin points on Melaka 2021, +21 on Johor 2026 and −5 on Negeri Sembilan 2026. A miss like Johor's would change Melaka's seat count far more than anything else.
- **No proven edge over simple rules at picking winners:** treat the seat ranking and the ranges as the useful outputs, not the single seat count.

### Does candidate incumbency help?

Tested on general elections held out of training, with and without the candidate features:

| Held-out election | Winners correct, without | Winners correct, with | Seat error\*, without | Seat error\*, with |
|---|---|---|---|---|
| GE13 (2013) | 138 of 165 | 140 of 165 | 9.6 pts | 9.2 pts |
| GE14 (2018) | 124 of 164 | 128 of 164 | 10.0 pts | 9.5 pts |
| GE15 (2022) | 146 of 165 | 149 of 165 | 12.0 pts | 11.1 pts |

\* Mean margin error after removing the statewide error.

Without the feature, the model underestimated PH by 5–9 points where PH's incumbent re-contested, and overestimated PH by 3–7 points where a rival incumbent did. Adding it gives a modest, consistent improvement. In Melaka 2026 it adds about 3.5 points to the PH side's margin in the 5 seats where its incumbent stands, and takes about 2.3 points off in the 12 seats with a BN or PN incumbent. Candidate age, sex and ethnicity are in the past data but not in the Melaka 2026 candidate list, so they are unused.

## Known limits

- No candidate, campaign or local-issue data. PN's local strength in Sungai Udang and Bemban was missed in 2021.
- Negeri Sembilan 2026 is the only full BN-PN pact election in the training data, so pact vote transfers are uncertain.
- Seat make-up uses the 2020 census and the 2022 voter roll, not the 2026 roll.
- Incumbency for Melaka 2026 comes from matching names with the 2021 winners. Taboh Naning's BN candidate (listed as "Acik Zul") could not be confirmed as the incumbent; counting him makes no material difference.
- Candidate features exist only for general elections in the training data, so their effect on state seats is borrowed from parliament seats.
- Other than incumbency, the ML model cannot see a seat's past results; the simulation does, through its 2021 carry-over.

## Reproduce it

Python 3.11+ (built with 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, scikit-learn 1.9).

```bash
pip install -r requirements.txt
./run_all.sh
```

All random seeds are fixed. A full run takes about two minutes and rebuilds every CSV and log in `simulation/` and `ml/`.

| Script | What it does |
|---|---|
| `simulation/prep_data.py` | Builds seat inputs: voter make-up, 2026 line-ups, 2021 residuals |
| `simulation/melaka_2026_model.py` | Runs the simulation, scenarios and the Negeri Sembilan replay |
| `simulation/backtest_2021.py` | Three-way backtest on Melaka 2021 |
| `simulation/backtest_checks.py` | Independent recount and stress tests of the backtest |
| `ml/build_training_data.py` | Builds the 1,022-row training table, with data cross-checks |
| `ml/train_evaluate.py` | Trains and scores models on held-out elections |
| `ml/predict_2026.py` | Version 3 ML forecast, error sizes, coverage check and feature importance |
| `ml/candidate_features.py` | Candidate incumbency features from name matching across elections |
| `ml/predict_2026_candidates.py` | Version 4 ML forecast with candidate features, and the tests above |

## Data and credits

| File | Source |
|---|---|
| `data/raw/census_*.csv`, `voters_ge15.csv`, `candidates_ge12–15.csv`, `candidates_prn15.csv` | [Thevesh/analysis-election-msia](https://github.com/Thevesh/analysis-election-msia) (GPL-3.0), compiled from DOSM and SPR data |
| `data/raw/melaka_2021_results.csv` | [Malay Mail, 21 Nov 2021](https://www.malaymail.com/amp/news/malaysia/2021/11/21/winners-and-losers-in-the-15th-melaka-state-election-a-detailed-account-of/2022468); totals match published party totals |
| Johor 2026 and Negeri Sembilan 2026 results (in `ml/build_training_data.py`) | [FMT Johor](https://www.freemalaysiatoday.com/category/nation/2026/07/12/all-the-winners-of-the-16th-johor-state-election), [FMT Negeri Sembilan](https://www.freemalaysiatoday.com/category/nation/2026/08/02/all-the-winners-of-the-16th-negeri-sembilan-state-election); majorities checked against [ElectionData.MY](https://electiondata.my) in all 92 seats |
| 2026 Melaka line-ups (in `simulation/prep_data.py`) | [The Star](https://www.thestar.com.my/news/nation/2026/11/01/bn-ph-one-on-one-in-nine-seats), [Malay Mail](https://www.malaymail.com/amp/news/malaysia/2026/10/31/friends-foes-and-four-awkward-clashes-whos-teaming-up-with-whom-in-the-melaka-polls/241283), [The Edge](https://theedgemalaysia.com/node/824058) |
| Seat boundaries in `docs/index.html` | [OpenDOSM](https://github.com/dosm-malaysia/data-open) (Department of Statistics Malaysia), Open Data Licence; not an official map |
| `data/raw/melaka_2026_candidates.csv` | [The Star's candidate table](https://www.thestar.com.my/news/nation/2026/10/31/interactive-melakas-28-seats---meet-the-candidates), with 2021 winners matched by name |
| Reported voter make-up for 12 seats (in `simulation/prep_data.py`) | The Edge, The Vibes, FMT and The Malaysian Insight; listed in the code |
| Malay support and turnout estimates | [Ong Kian Ming in The Edge](https://theedgemalaysia.com/node/813035) |

## Licence

GPL-3.0, to match the licence of the bundled data from Thevesh/analysis-election-msia. See [LICENSE](LICENSE).

## Disclaimer

An independent personal project, not affiliated with any employer, party or polling organisation. It is a statistical exercise with wide uncertainty and should not be read as a prediction of certainty or a recommendation on how to vote.
