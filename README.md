# La chuleta ha muerto: auditing the ML cheat sheet

Every beginner gets the same cheat sheet: "XGBoost for tables, Random Forest if you have little data, ARIMA for
short series…". This repository puts ten of those rules, plus two about foundation models, to the test on **125 real
prediction problems** built from open data. Three hold up, one makes no difference, one is false and five cannot be shown
to be true on this data.

**[See the corrected exam](https://alejandrorodriguezcervera.github.io/ml-cheatsheet-audit/)** (in Spanish) ·
**[Watch the live model league](https://alejandrorodriguezcervera.github.io/ml-cheatsheet-audit/liga/)**

![The exam and its grade](docs/portada.png)

## Results

| | Rule | Verdict | Mean difference [95 % CI] | Wins | First round |
|---|---|---|---|---|---|
| 1 | For tables, use XGBoost | 🟰 tie | -0.000 [-0.02, +0.02] | 31 of 71 | unproven |
| 2 | With little data, prefer Random Forest to boosting | ❔ unproven | +0.04 [-0.04, +0.14] | 11 of 20 | unproven |
| 3 | With little data, use a simple linear model | ❔ unproven | +0.03 [-0.15, +0.19] | 13 of 20 | unproven |
| 4 | Random Forest works out of the box; boosting needs tuning | ✅ confirmed | +0.09 [+0.04, +0.16] | 59 of 71 | confirmed |
| 5 | Neural networks lose to trees on tables | ✅ confirmed | +0.13 [+0.09, +0.16] | 66 of 71 | confirmed |
| 6 | Follow the scikit-learn map | ❌ busted | -0.02 [-0.04, -0.002] | 25 of 71 | busted |
| 7 | Trees cannot extrapolate; use a linear model outside the known range | ❔ unproven | +0.28 [-0.38, +0.89] | 5 of 9 | no new problems |
| 8 | For short series, use ARIMA rather than machine learning | ❔ unproven | -0.11 [-0.24, +0.02] | 5 of 19 | no new problems |
| 9 | For daily data with strong seasonality, use Prophet | ✅ confirmed | +0.16 [+0.06, +0.25] | 17 of 23 | confirmed |
| 10 | For time series, use an LSTM | ❔ unproven | -0.04 [-0.10, +0.02] | 24 of 54 | unproven |
| + | Foundation models for tables are hype | ❌ busted | -0.03 [-0.06, -0.01] | 15 of 71 | unproven |
| + | Foundation models for time series are hype | ❌ busted | -0.34 [-0.41, -0.27] | 4 of 54 | busted |

A rule is **confirmed** only if the average advantage is at least 2 % and the whole 95 % bootstrap interval is on its
side; **busted** is the mirror image; **tie** means the whole interval is within 2 % of zero; **unproven** means this data cannot settle it. Differences are in skill points
for tables (0 = always answering the mean, 1 = the best model on that problem) and in log error for series.

What stands out:

- **Among the classics, the brand hardly matters.** Tuned LightGBM (0.94), XGBoost (0.94), CatBoost (0.93) and Random
  Forest (0.93) are within the Nemenyi critical difference of each other. Tuning matters more: it adds 16 points to
  XGBoost and 7 to Random Forest.
- **TabICL v2, untouched, is the best model on 42 of 71 tables** and beats tuned XGBoost on 56. With 20,000 rows
  the two are level, and TabICL then needs about 11 minutes on one core.
- **Prophet's pass comes from Madrid.** It beats ARIMA on 15 of 16 daily series there and on 2 of 7 elsewhere.
- **With 50 rows it depends on the tables.** On the first ten the linear model scores 0.82 and Random Forest 0.36; on the ten
  new ones, 0.66 and 0.77.
- **Chronos-3 and TimesFM 2.5 make 32 % and 29 % less error than repeating the last cycle**, with no training. Among
  the rest, only XGBoost clears that bar, and barely (10 % [0.5, 17]).

### Two rounds

The first round had 78 problems, all from Madrid, and was already published when I looked at what was missing: large
tables, wide tables, several classes, tiny tables, hourly series and other places. The second round adds 30 tables and 17
series. [`PLAN.md`](PLAN.md) was pushed before running any model on them: 26 tables drawn at random by quota from
[BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena), four Spanish ones, and the promise that the official
grade would be the one of all problems together. The rules, the margin and the statistics did not change. Both rounds give
the same grade, 3 out of 10.

Verdicts inside each kind of problem (not graded, groups overlap, "–" means fewer than five problems):

| Rule | Outside Madrid | 20,000 rows | ≤ 400 rows | ≥ 60 columns | 3+ classes | Hourly | Daily | Monthly |
|---|---|---|---|---|---|---|---|---|
| 1. For tables, use XGBoost | unproven | tie | confirmed | unproven | unproven | – | – | – |
| 2. With little data, prefer Random Forest to boosting | unproven | – | – | – | – | – | – | – |
| 3. With little data, use a simple linear model | unproven | – | – | – | – | – | – | – |
| 4. Random Forest works out of the box; boosting needs tuning | unproven | unproven | confirmed | unproven | unproven | – | – | – |
| 5. Neural networks lose to trees on tables | confirmed | confirmed | confirmed | confirmed | confirmed | – | – | – |
| 6. Follow the scikit-learn map | unproven | unproven | unproven | unproven | unproven | – | – | – |
| 9. For daily data with strong seasonality, use Prophet | unproven | – | – | – | – | – | – | – |
| 10. For time series, use an LSTM | unproven | – | – | – | – | unproven | busted | unproven |
| +. Foundation models for tables are hype | busted | unproven | busted | busted | busted | – | – | – |
| +. Foundation models for time series are hype | busted | – | – | – | – | busted | busted | busted |

The four Spanish tables, which are not a usual benchmark:

| RMSE | XGBoost | LightGBM | Random Forest | Neural net | TabICL v2 | No model |
|---|---|---|---|---|---|---|
| Flat prices in Barcelona, € | 89,980 | 85,930 | 90,850 | 96,850 | 75,940 | 288,300 |
| Flat prices in Valencia, € | 67,030 | 65,300 | 69,190 | 98,790 | 60,800 | 193,100 |
| Fuel price at a station, €/l | 0.067 | 0.065 | 0.072 | 0.068 | 0.069 | 0.202 |
| Street noise in Barcelona, dB | 5.1 | 5.0 | 4.9 | 5.4 | 5.2 | 6.8 |

Rule 6 is the weakest verdict: removing any one of 14 problems would turn it into *unproven*. No other verdict above changes
when a single problem is left out, except rule 8 (2 problems).

## Where the rules come from

I picked ten pieces of advice that guides and courses keep repeating. A source shows that the advice exists or has some
support, not that it is true: that is what the exam checks.

| # | Source | Support |
|---|---|---|
| 1, 5 | [Grinsztajn et al. 2022](https://arxiv.org/abs/2207.08815) | direct |
| 2 | [Google, Decision Forests course](https://developers.google.com/machine-learning/decision-forests/overfitting-gbdt?hl=en) | indirect: boosting can overfit, random forests do not |
| 3 | [Manning et al., Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/choosing-what-kind-of-classifier-to-use-1.html) | partial: about text classifiers |
| 4 | [Probst et al. 2019](https://jmlr.org/papers/v20/18-444.html) | direct |
| 6 | [scikit-learn map](https://scikit-learn.org/stable/machine_learning_map.html) | the map itself |
| 7 | [scikit-learn, Decision Trees](https://scikit-learn.org/stable/modules/tree.html) | direct for trees |
| 8 | [Makridakis et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5870978), [Cerqueira et al. 2019](https://arxiv.org/abs/1909.13316) | direct |
| 9 | [Prophet README](https://github.com/facebook/prophet) | the authors' own recommendation |
| 10 | [CodeSignal LSTM course](https://codesignal.com/learn/courses/time-series-forecasting-with-lstms/lessons/introduction-to-time-series-forecasting-with-lstms) | example of the advice |

The two bonus questions are mine. The sources for rules 2, 3, 7, 8 and 10 were added after the results. They are listed
here because `rules.yaml` stays as it was before the first run.

## How the exam works

- **Same budget for everyone.** Each model is scored as it comes and after 20 seconds of single-core tuning (TPE,
  at most 60 trials). Up to 3,000 training rows, 1,000 unseen test rows, three splits. The eight large tables of the second
  round use 20,000 and 2,000 rows and 60 seconds, and the second round has two splits. People, buildings or places
  that repeat never cross the split.
- **Fresh series.** 71 tables and 54 series. All forecasts start after January 2025, the training cutoff of Chronos-3.
- **Controlled worlds.** Eight synthetic experiments change one thing at a time: rows, noise, curvature, interactions,
  useless columns, distance from the training range, drift and class imbalance.
- **Statistics.** One paired difference per dataset, bootstrap over datasets, Friedman test with Nemenyi critical
  difference. `best_rival` is chosen for every dataset by looking only at the others.
- **Beyond the score.** Calibration, stability after retraining on 90 % of the rows, and time.

### Pre-registration and what changed afterwards

[`rules.yaml`](src/chuleta/rules.yaml) and [`stats.py`](src/chuleta/stats.py) were committed before the first run and
have not been edited since. Three things did change, and you should know them:

1. **Data swap, before any result.** In the first round, fifteen datasets were replaced because other projects of mine already use
   their sources.
2. **Neural net, after a first look.** A threading bug left the net with about two tuning trials instead of dozens.
   All tables were run again from zero.
3. **Lag models, after a first look.** XGBoost, Random Forest and the linear model only trained on the most recent
   part of each series while the LSTM saw all of it. With that head start the LSTM rule came out *confirmed*
   (+0.12 [+0.02, +0.23]). With equal history it is *unproven*. The first run is kept in `results/tables/series-first.parquet`.

All three belong to the first round. One more check there: the net sets rows aside to decide when to stop, which hurts it when positives are rare. Training on
every row does not change its verdict (confirmed, +0.12 [+0.06, +0.18]).

### Does the error measure matter?

The score is R² on 26 numeric tables, ROC AUC on 45 classification tables and MASE on the series
([Hyndman and Koehler 2006](https://doi.org/10.1016/j.ijforecast.2006.03.001)). R² alone does not say how far off a model
is: [Alexander et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4530125) ask for it next to the test RMSE, while
[Chicco et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8279135/) prefer it because RMSE and MAE depend on the
units. So the website shows RMSE and MAE in euros, minutes or passengers, and the seven rules judged on real tables were
judged again with both:

| Rule | R² (official) | RMSE | MAE | RMSE, real units | MAE, real units |
|---|---|---|---|---|---|
| 1. XGBoost for tables | tie | tie | tie | **unproven** | **unproven** |
| 2. Forest with little data | unproven | unproven | unproven | – | – |
| 3. Linear with little data | unproven | unproven | unproven | – | – |
| 4. Forest needs no tuning | confirmed | confirmed | confirmed | confirmed | confirmed |
| 5. Nets lose on tables | confirmed | confirmed | confirmed | confirmed | confirmed |
| 6. scikit-learn map | busted | busted | **unproven** | busted | busted |
| + Foundation models are hype | busted | busted | busted | busted | busted |

This check was added after the first round and does not change the grade. Sixteen targets are learned as logarithms; "real
units" undoes the logarithm, where a few huge cases weigh a lot. For that, `chuleta run errors` trains the finished
models of the first round again with the parameters already found, and the original R² comes back the same. Models were tuned for R² in
every column.

### What this cannot tell you

Several series are related, so 125 problems are fewer than 125 independent ones. Tuning is short and everything runs on a
CPU. The public tables are well known: the designers of any of these models may have tried them on some, so the four
Spanish ones are worth a separate look. With 50 or 100 rows of a table with 2 to 6 % of positives, some training samples have only one
class and several models fail; those runs are left out. There are no new monthly series. TabICL v2, TabPFN v2, Chronos-3 mini and TimesFM 2.5 are used
as they come, without fine-tuning. The extrapolation rule is judged on synthetic data only.
There are no images or long texts, where neural nets usually do best
([LeCun, Bengio and Hinton 2015](https://doi.org/10.1038/nature14539)).

## The league

Every morning twelve teams (eleven models and their median) forecast tomorrow's Madrid: cars parked at noon and at night, reports
by neighbours, temperature and wind. They meet in a double round robin; a goal is an error at least 5 % smaller than
the rival's. Forecasts are committed by [a scheduled workflow](.github/workflows/league.yml) before the day they are
about, so the git history is the proof. The preseason is a back-test and is labelled as such.

## Run it

```bash
uv venv && uv pip install -e ".[foundation]" --group dev
chuleta run tabular        # also: curve, synthetic, series, short, check-tables, errors, *-more; resumable
chuleta report             # verdicts + docs/data/results.json
chuleta league             # one matchday
pytest
```

The cleaned datasets are in `data/benchmark`, so nothing has to be downloaded; `chuleta data` rebuilds them from the
original files; the 159 from Madrid are listed with their hashes in [`sources.json`](src/chuleta/sources.json). Raw results are Parquet files in
`results/tables`. The full benchmark takes about twelve hours on four cores.

| Path | What is inside |
|---|---|
| `src/chuleta/rules.yaml` | the rules, their test and their source |
| `src/chuleta/tasks.py`, `series.py` | how each problem is built, with leakage guards |
| `src/chuleta/expansion.py`, `arena.json` | the second round: random draw, sources and licences |
| `src/chuleta/tabular.py`, `forecast.py`, `synth.py` | the models and the synthetic worlds |
| `src/chuleta/stats.py`, `report.py` | from raw runs to verdicts |
| `src/chuleta/league.py` | the live league |
| `docs/` | the website, plain HTML, CSS and JavaScript |

## Data and licences

Origin of the data: Ayuntamiento de Madrid ([datos.madrid.es](https://datos.madrid.es)) and Calle 30, CC BY 4.0;
EMT Madrid open data ([datos.emtmadrid.es](https://datos.emtmadrid.es)), under its own terms of use.

Second round: street noise, © Ajuntament de Barcelona, CC BY 4.0, through
[barcelona-noise-hourly](https://huggingface.co/datasets/carlesonielfa/barcelona-noise-hourly); fuel prices, CC BY 4.0, through
[Spain-Fuel-Prices](https://huggingface.co/datasets/xus/Spain-Fuel-Prices); flats, [idealista18](https://github.com/paezha/idealista18), ODbL 1.0, which also
covers the two derived tables here; hourly trip counts from the public files of Bluebikes, Divvy, Bay Wheels and Capital
Bikeshare, under their data licence agreements; 26 tables from
[BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena), each with its own open licence and original link in
[`arena.json`](src/chuleta/arena.json).

The data has been
filtered and aggregated; free text that could identify people was reduced to a category. The code is MIT. Built with
PriorLabs-TabPFN.
