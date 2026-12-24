import json

from chuleta import expansion, runner, tasks
from chuleta.report import OUT


def test_the_draw_fills_every_quota_without_repeating():
    draw = expansion.draw()
    names = [n for group in draw.values() for n in group]
    assert {k: len(v) for k, v in draw.items()} == {"large": 4, "wide": 6, "multiclass": 8, "tiny": 8}
    assert len(set(names)) == 26
    assert draw == expansion.DRAW


def test_the_first_round_is_still_the_same():
    first = {job.split("#")[0] for job, _ in runner.plan("tabular")[1]}
    assert len(first) == 41 and not first & set(expansion.TABLES)
    assert all(tasks.SPECS[t].stage == 1 for t in first)


def test_published_results_cover_every_problem():
    d = json.loads(OUT.read_text())
    assert set(d["tabular"]["tasks"]) == set(tasks.SPECS) and len(d["series"]["series"]) == 54
    assert all(v is not None for t in d["tabular"]["tasks"].values() for v in t["scores"].values())
