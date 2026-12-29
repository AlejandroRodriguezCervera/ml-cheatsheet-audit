"""Command line: ``chuleta run tabular``, ``chuleta report``, ``chuleta league``."""

from __future__ import annotations

import typer

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)


@app.command()
def data(download: bool = typer.Option(True, help="Fetch the raw open data first (about 1.2 GB).")):
    """Rebuild the benchmark datasets from the original open-data files."""
    from . import series, sources, tasks

    if download:
        sources.download_all()
    first = list(tasks.SPECS)
    from . import expansion

    if download:
        expansion.download()
    for name in expansion.TABLES:
        shape = tasks.materialise(name, expansion.MAX_LARGE if name in expansion.LARGE else tasks.MAX_ROWS).shape
        typer.echo(f"{name:44s}{shape}")
    typer.echo(f"more series: {expansion.build_series()['series'].nunique()}")
    for name in first:
        typer.echo(f"{name:24s}{tasks.materialise(name).shape}")
    typer.echo(f"series: {series.build()['series'].nunique()}")


@app.command()
def data2():
    """Fetch the images, texts and big tables (about 3.5 GB)."""
    from .part2.common import download

    download()


@app.command()
def run(
    experiment: str = typer.Argument(
        help="tabular, curve, synthetic, series, short, check-tables, errors, tabular-more, curve-more, series-more; "
        "images, texts, big, speed, texts-check, big-check"
    ),
    workers: int = typer.Option(4, help="Parallel jobs; each one uses a single core."),
    minutes: float = typer.Option(None, help="Stop starting new jobs after this long. Run again to continue."),
    model: list[str] = typer.Option(None, help="Only these models."),
):
    """Run (or continue) an experiment. Finished jobs are read from DuckDB and skipped."""
    from .runner import run as go

    finished, pending = go(experiment, workers, minutes, model)
    typer.echo(f"{experiment}: {finished} jobs done now, {pending} pending")


@app.command()
def report():
    """Judge the rules and write docs/data/results.json and docs/data/second.json."""
    from .part2.report import build as second
    from .report import build

    for rule in build()["rules"] + second()["rules"]:
        typer.echo(
            f"{rule['verdict']:10s}{rule['mean']:+.3f} [{rule['low']:+.3f}, {rule['high']:+.3f}]  {rule['rule']}"
        )


@app.command()
def tryout(
    file: str = typer.Argument(help="Python file with a function forecast(history, day)."),
    days: int = typer.Option(7, help="How many past days to play."),
):
    """Try your own model against the league on past days, before sending it."""
    import runpy

    from .league import STADIUMS, tryout

    errors, record = tryout(runpy.run_path(file)["forecast"], days)
    ranks = errors.rank(axis=1)["yours"]
    for k in errors.index:
        typer.echo(
            f"{STADIUMS[k].label:24s}error {errors.loc[k, 'yours']:7.3f}   place {ranks[k]:.0f} of {errors.shape[1]}"
        )
    typer.echo("Against all the teams: " + ", ".join(f"{n} {what}" for what, n in record.items()))


@app.command()
def league():
    """Daily job of the live league: refresh data, issue tomorrow's forecasts, rebuild the table."""
    from .league import play

    typer.echo(f"{play()} seasons on file")


if __name__ == "__main__":
    app()
