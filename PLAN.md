# Plan for the second round

Written and pushed on 23 December 2026, before running any model on the new problems. The first round had already been
run and published, so this plan was made knowing its results. What it fixes in advance is which problems are added and
how the rules are judged.

## Why

The first round had 78 problems, all from Madrid. Looking at it by groups showed four gaps: 32 of 41 tables train on
exactly 3,000 rows and none on more, half the tables have 8 columns or fewer, only 3 have more than two classes, and
only 2 of 37 series are hourly.

## What is added

| Group | Tables | How they are chosen |
|---|---|---|
| Large, 20,000 training rows | 4 | drawn at random: at least 25,000 rows, at most 50 columns |
| Wide | 6 | drawn at random: at least 60 columns and 500 rows |
| More than two classes | 8 | drawn at random: three or more classes with 400 rows, or five or more |
| Tiny | 8 | drawn at random: 400 rows or fewer |
| Spain outside Madrid, large | 4 | flats in Barcelona and in Valencia, fuel prices, street noise in Barcelona |

The random draws come from [BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena), with seed 20261223, among
the tables with an open licence, no free text, no time order and at most 250 columns. The code is `draw()` in
[`expansion.py`](src/chuleta/expansion.py) and the full list, with licences, is in [`arena.json`](src/chuleta/arena.json).

Seventeen series are added: noise at nine random sensors in Barcelona (six hourly, three daily) and shared bikes in Boston,
Chicago, San Francisco and Washington (hourly and daily). As before, every forecast starts after January 2025.

Ten of the new tables, drawn with the same seed, also join the test with 50, 100 and 250 rows.

## How it is run

Same models and same code. Two splits per table. Large tables train on up to 20,000 rows, are tested on 2,000 and get 60
seconds of tuning instead of 20, for every model alike. TabPFN v2 was built for 10,000 rows, so it gets a random 10,000.
Prophet is given American holidays for the American cities.

## How it is judged

- `rules.yaml` and `stats.py` do not change: same comparisons, same 2 % margin, same 95 % interval, one vote per dataset.
- The official grade becomes the one of all problems together, whatever it is. The first grade stays published next to it.
- Rules 7 and 8 get no new problems: one uses synthetic data and the other short monthly series.
- Results are also shown by group (Madrid or elsewhere, size, columns, classes, frequency). Groups are not graded.
- If a run breaks, it is listed as failed, as in the first round.

## Known limits

Public tables such as these are the ones researchers use to design models, and some date from the eighties. TabICL and
TabPFN learn from synthetic tables, but their designers may have checked them on some of these. The four Spanish tables
are shown apart for that reason. There are still no images, long texts or millions of rows.
