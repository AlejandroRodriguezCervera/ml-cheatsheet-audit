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
    for name in tasks.SPECS:
        typer.echo(f"{name:24s}{tasks.materialise(name).shape}")
    typer.echo(f"series: {series.build()['series'].nunique()}")


@app.command()
def run(
    experiment: str = typer.Argument(help="tabular, curve, synthetic, series or short"),
    workers: int = typer.Option(4, help="Parallel jobs; each one uses a single core."),
    minutes: float = typer.Option(None, help="Stop starting new jobs after this long. Run again to continue."),
    model: list[str] = typer.Option(None, help="Only these models."),
):
    """Run (or continue) an experiment. Finished jobs are read from DuckDB and skipped."""
    from .runner import run as go

    finished, pending = go(experiment, workers, minutes, model)
    typer.echo(f"{experiment}: {finished} jobs done now, {pending} pending")


if __name__ == "__main__":
    app()
