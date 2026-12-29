# La chuleta ha muerto: auditing the ML cheat sheet

Every beginner gets the same cheat sheet: "XGBoost for tables, Random Forest if you have little data, ARIMA for
short series…". This repository puts twenty of those rules, plus two about foundation models, to the test on **162 real
prediction problems** built from open data: tables, time series, images, texts and tables with a million rows. Seven hold up,
one makes no difference, four are false and eight cannot be shown to be true on this data. Grade: **3.5 out of 10**.

**[See the corrected exam](https://alejandrorodriguezcervera.github.io/ml-cheatsheet-audit/)** (in Spanish) ·
**[Watch the live model league](https://alejandrorodriguezcervera.github.io/ml-cheatsheet-audit/liga/)**

![The exam and its grade](docs/portada.png)

## Results

| | Rule | Verdict | Mean difference [95 % CI] | Wins |
|---|---|---|---|---|
| 1 | For tables, use XGBoost | 🟰 tie | -0.000 [-0.02, +0.02] | 31 of 71 |
| 2 | With little data, prefer Random Forest to boosting | ❔ unproven | +0.04 [-0.04, +0.14] | 11 of 20 |
| 3 | With little data, use a simple linear model | ❔ unproven | +0.03 [-0.15, +0.19] | 13 of 20 |
| 4 | Random Forest works out of the box; boosting needs tuning | ✅ confirmed | +0.09 [+0.04, +0.16] | 59 of 71 |
| 5 | Neural networks lose to trees on tables | ✅ confirmed | +0.13 [+0.09, +0.16] | 66 of 71 |
| 6 | Follow the scikit-learn map | ❌ busted | -0.02 [-0.04, -0.002] | 25 of 71 |
| 7 | Trees cannot extrapolate; use a linear model outside the known range | ❔ unproven | +0.28 [-0.38, +0.89] | 5 of 9 |
| 8 | For short series, use ARIMA rather than machine learning | ❔ unproven | -0.11 [-0.24, +0.02] | 5 of 19 |
| 9 | For daily data with strong seasonality, use Prophet | ✅ confirmed | +0.16 [+0.06, +0.25] | 17 of 23 |
| 10 | For time series, use an LSTM | ❔ unproven | -0.04 [-0.10, +0.02] | 24 of 54 |
| 11 | For images, use a convolutional network | ✅ confirmed | +0.18 [+0.11, +0.25] | 14 of 14 |
| 12 | With few images, do not train from scratch; use a pretrained network | ❔ unproven | +0.03 [-0.07, +0.16] | 8 of 14 |
| 13 | With few images, use data augmentation | ✅ confirmed | +0.20 [+0.14, +0.24] | 14 of 14 |
| 14 | For text, fine-tune a transformer | ✅ confirmed | +0.21 [+0.09, +0.36] | 12 of 14 |
| 15 | With few texts, start with naive Bayes | ❔ unproven | +0.03 [-0.008, +0.06] | 7 of 14 |
| 16 | With few examples, do not fine-tune; put a linear model on top of the pretrained network | ❌ busted | -0.27 [-0.40, -0.14] | 3 of 14 |
| 17 | With millions of rows, neural networks win | ❔ unproven | -0.02 [-0.04, +0.004] | 2 of 9 |
| 18 | More data beats a better algorithm | ❌ busted | -0.15 [-0.31, -0.03] | 2 of 9 |
| 19 | With more than 100,000 rows, use a linear model with SGD | ❌ busted | -0.28 [-0.43, -0.16] | 0 of 9 |
| 20 | With a lot of data, LightGBM is faster than XGBoost | ✅ confirmed | +1.15 [+1.01, +1.32] | 9 of 9 |
| + | Foundation models for tables are hype | ❌ busted | -0.03 [-0.06, -0.01] | 15 of 71 |
| + | Foundation models for time series are hype | ❌ busted | -0.34 [-0.41, -0.27] | 4 of 54 |

A rule is **confirmed** only if the average advantage is at least 2 % and the whole 95 % bootstrap interval is on its
side; **busted** is the mirror image; **tie** means the whole interval is within 2 % of zero; **unproven** means this data cannot settle it. Differences are in skill points
for tables, images and texts (0 = always giving the same answer, 1 = the best model on that problem), in log error for series and in
log seconds for rule 20 (LightGBM takes about a third of the time).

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
- **Pretrained does not always win.** ResNet-18 helps with 100 images, ties with 500, and loses on six medical collections.
  DINOv2, run only as a reference, does better: 95 points with 100 images against 81 for the net trained from scratch.
- **Fine-tuning wins even with 50 texts.** It takes about 21 minutes on one core with 2,000 texts, against 20 seconds for
  TF-IDF.
- **A million rows do not make up for a weak model.** XGBoost goes from 86 to 99 points between 10,000 and a million rows, the
  linear model from 64 to 71.

### How the exam grew

Each part was planned and pushed before running any model on it.

1. **Ten rules, 78 problems from Madrid.**
2. **The same ten rules, 47 more problems** ([`PLAN.md`](PLAN.md)), because large tables, wide tables, several classes, tiny
   tables, hourly series and other places were missing: 26 tables drawn at random by quota from
   [BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena), four Spanish ones and 17 series. Two verdicts changed:
   rule 1 went from *unproven* to *tie* and the tabular bonus question from *unproven* to *busted*.
3. **Ten more rules, 37 more datasets** ([`PLAN2.md`](PLAN2.md)): 14 of images, 14 of texts (four in Spanish) and 9 tables with
   more than a million rows.

`PLAN2.md` describes the third part as a second exam with its own grade, and that is how it was first published: 3 out of 10 for
rules 1 to 10 and 4 out of 10 for rules 11 to 20. They are now one exam. This changes no verdict.

Verdicts of the rules on tables and series inside each kind of problem (not graded, groups overlap, "–" means fewer than five problems):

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

Some verdicts are fragile. Removing any one of 14 problems would turn rule 6 into *unproven*, and two would change rule 8. Without the
Madrid contracts rule 15 would be confirmed; without Higgs rule 17 would be busted.

## Where the rules come from

I picked twenty pieces of advice that guides and courses keep repeating. A source shows that the advice exists or has some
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
| 11 | [LeCun, Bengio & Hinton 2015](https://doi.org/10.1038/nature14539) | direct |
| 12 | [Stanford CS231n](https://cs231n.github.io/transfer-learning/) | direct |
| 13 | [Shorten & Khoshgoftaar 2019](https://link.springer.com/doi/10.1186/S40537-019-0197-0) | direct |
| 14 | [Devlin et al. 2019](https://aclanthology.org/N19-1423/) | direct |
| 15 | [Ng & Jordan 2001](https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html) | direct |
| 16 | [Stanford CS231n](https://cs231n.github.io/transfer-learning/) | about images; usually repeated for text |
| 17 | [Ng, Machine Learning Yearning](https://home-wordpress.deeplearning.ai/wp-content/uploads/2022/03/andrew-ng-machine-learning-yearning.pdf) | general advice on large data |
| 18 | [Banko & Brill 2001](https://aclanthology.org/P01-1005/) | direct |
| 19 | [scikit-learn map](https://scikit-learn.org/stable/machine_learning_map.html) | the map itself |
| 20 | [Ke et al. 2017](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) | direct |

The two bonus questions are mine. The sources for rules 2, 3, 7, 8 and 10 were added after the results. They are listed
here because `rules.yaml` stays as it was before the first run.

## How the exam works

- **Same budget for everyone.** On the 71 tables, each model is scored as it comes and after 20 seconds of single-core tuning (TPE,
  at most 60 trials). Up to 3,000 training rows, 1,000 unseen test rows, three splits. The eight largest
  use 20,000 and 2,000 rows and 60 seconds, and the 47 added problems have two splits. People, buildings or places
  that repeat never cross the split.
- **Images, texts and big tables.** Up to 4,000 images or 2,000 texts to learn from. A million rows to train and 100,000 to
  test, which never share a day, street, station or dealer. Details in [`PLAN2.md`](PLAN2.md).
- **Fresh series.** All forecasts start after January 2025, the training cutoff of Chronos-3.
- **Controlled worlds.** Eight synthetic experiments change one thing at a time: rows, noise, curvature, interactions,
  useless columns, distance from the training range, drift and class imbalance.
- **Statistics.** One paired difference per dataset, bootstrap over datasets, Friedman test with Nemenyi critical
  difference. `best_rival` is chosen for every dataset by looking only at the others.
- **Beyond the score.** Calibration, stability after retraining on 90 % of the rows, and time.

### Pre-registration and what changed afterwards

[`rules.yaml`](src/chuleta/rules.yaml), [`part2/rules.yaml`](src/chuleta/part2/rules.yaml) and
[`stats.py`](src/chuleta/stats.py) were committed before running the models they judge and have not been edited since. Six things did
change, and you should know them:

1. **Data swap, before any result.** In the first round, fifteen datasets were replaced because other projects of mine already use
   their sources.
2. **Neural net, after a first look.** A threading bug left the net with about two tuning trials instead of dozens.
   All tables were run again from zero.
3. **Lag models, after a first look.** XGBoost, Random Forest and the linear model only trained on the most recent
   part of each series while the LSTM saw all of it. With that head start the LSTM rule came out *confirmed*
   (+0.12 [+0.02, +0.23]). With equal history it is *unproven*. The first run is kept in `results/tables/series-first.parquet`.
4. **Linear models on texts were run again.** Their regularisation grid was too narrow for normalised embeddings, and ties in
   cross-validation went to the weakest model. The decision came before seeing the new result. With the planned runs naive
   Bayes would be *confirmed* and the grade would be 4.
5. **SGD on big tables was run again** with inputs clipped at five deviations and smaller steps, because outliers made it diverge. No
   verdict changes.
6. **One table was left out after the runs.** In "is this sighting a bird?" an empty column gives the answer away and every model
   scores 100 %. With it, all verdicts are the same.

Both sets of runs are in `results/tables` (`texts`, `texts-check`, `big`, `big-check`).

The first three belong to the first 78 problems. One more check there: the net sets rows aside to decide when to stop, which hurts it when positives are rare. Training on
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

Several series are related, so 162 problems are fewer than 162 independent ones. Tuning is short and everything runs on a
CPU. The public tables are well known: the designers of any of these models may have tried them on some, so the four
Spanish ones are worth a separate look. With 50 or 100 rows of a table with 2 to 6 % of positives, some training samples have only one
class and several models fail; those runs are left out. There are no new monthly series. TabICL v2, TabPFN v2, Chronos-3 mini and TimesFM 2.5 are used
as they come, without fine-tuning. The extrapolation rule is judged on synthetic data only.
Without a GPU, nets are small
and the one trained from scratch sees images of at most 64 pixels. The pretrained networks may have seen some of the public images and
texts. The toxic comments are not judged with 50 texts, where no model beats chance.

## The league

Every morning thirteen teams (twelve models and their median) answer eight questions about tomorrow's Madrid. A goal is an error
at least 5 % smaller than the rival's, and every day each team plays one rival. A season is a double
round robin of 26 days, with one team resting each day.

| Kind of question | Stadiums | Error |
|---|---|---|
| A number | cars parked at night, temperature, wind | absolute error |
| A table | how full each of 18 car parks will be at noon; reports by neighbours in each of 21 districts | mean absolute error |
| Yes or no, with a probability | will a car park pass 90 %? will a district get more reports than a week before? will it rain? | Brier score |

Time series models forecast each series on its own and turn their interval into a probability. The linear model, Random Forest, XGBoost
and TabICL get one row per place and day, with the latest figures, the same weekday of earlier weeks and the calendar. Every team that
can use public holidays knows them.

Answers are committed by [a scheduled workflow](.github/workflows/league.yml) before the day they are about, one file per day in
`data/league/days`, so the git history is the proof.

**Some matchdays are simulated.** The league started on 24 December 2026 with seven daily series, which suited the time series models.
On 29 December it moved to this format, and the preseason and the first six matchdays of season 1 were computed again with it, after the
fact. Each model only saw data from before each matchday, but those files say `simulated` and the website marks them in red. From
matchday 7 (30 December) on, answers are issued live. The live forecasts of the first format are kept in `data/league/first-format`.

### Send your model

Next season is open. [Ask for a model](https://github.com/AlejandroRodriguezCervera/ml-cheatsheet-audit/issues/new?template=pedir-modelo.yml)
you would like to see, or [send your own](https://github.com/AlejandroRodriguezCervera/ml-cheatsheet-audit/issues/new?template=enviar-modelo.yml).
It is one Python file with a function `forecast(history, day)`; [`examples/my_model.py`](examples/my_model.py) is a working one to
start from. `chuleta tryout examples/my_model.py` plays it against the thirteen teams on the last known days. Only `uv pip install -e .` is
needed for that.

It has to run on a CPU in about two minutes a day, use only the data it is given (and public holidays) and have an open licence. The
code is read before it joins; nothing that arrives in an issue is run automatically. Vote for candidates with a 👍 on their issue.

## Run it

```bash
uv venv && uv pip install -e ".[foundation]" --group dev
chuleta run tabular        # also: curve, synthetic, series, short, check-tables, errors, *-more; resumable
chuleta data2              # about 3.5 GB; then run images, texts, big, speed, *-check
chuleta report             # verdicts + docs/data/*.json
chuleta league             # one matchday
chuleta tryout my_model.py # your model against the league on past days
pytest
```

The cleaned datasets are in `data/benchmark`, so nothing has to be downloaded; `chuleta data` rebuilds them from the
original files; the 159 from Madrid are listed with their hashes in [`sources.json`](src/chuleta/sources.json). Raw results are Parquet files in
`results/tables`. The full benchmark takes about
26 hours on four cores. The images, texts and big tables are not in the repository; `data2` downloads them, except the arXiv metadata, which goes by hand in `data/raw/text/arxiv.gz`.

| Path | What is inside |
|---|---|
| `src/chuleta/rules.yaml` | the rules, their test and their source |
| `src/chuleta/tasks.py`, `series.py` | how each problem is built, with leakage guards |
| `src/chuleta/expansion.py`, `arena.json` | the 47 added problems: random draw, sources and licences |
| `src/chuleta/tabular.py`, `forecast.py`, `synth.py` | the models and the synthetic worlds |
| `src/chuleta/stats.py`, `report.py` | from raw runs to verdicts |
| `src/chuleta/part2/` | images, texts and million-row tables: rules, sources, models and judging |
| `src/chuleta/league.py`, `league_models.py` | the live league and how each team answers |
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

Images, texts and big tables: every source and licence is in [`part2/data.yaml`](src/chuleta/part2/data.yaml).

The data has been
filtered and aggregated; free text that could identify people was reduced to a category. The code is MIT. Built with
PriorLabs-TabPFN.
