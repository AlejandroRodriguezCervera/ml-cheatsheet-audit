"""Download and read the raw open-data files listed in ``sources.json``."""

from __future__ import annotations

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SOURCES = json.loads((Path(__file__).parent / "sources.json").read_text(encoding="utf-8"))


def download(source: dict) -> Path:
    path = RAW / f"{source['key']}.csv"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with httpx.stream("GET", source["url"], follow_redirects=True, timeout=300) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_bytes(1 << 20):
                handle.write(chunk)
    if "member" in source:  # one file of a ZIP archive
        with zipfile.ZipFile(tmp) as archive:
            path.write_bytes(archive.read(source["member"]))
        tmp.unlink()
    else:
        tmp.rename(path)
    return path


def download_all(workers: int = 6) -> None:
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(download, SOURCES))


def read(key: str, max_rows: int | None = None) -> pd.DataFrame:
    """Read a raw semicolon-separated file as text; the portal mixes UTF-8 and cp1252."""
    data = (RAW / f"{key}.csv").read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    sep = ";" if ";" in text.lstrip()[:200] else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype="object", on_bad_lines="skip", nrows=max_rows)
    if sum(str(c).startswith("Unnamed") for c in df.columns) > df.shape[1] / 2:
        top = int((df.notna().mean(axis=1) > 0.5).argmax())  # a title sits above the real header
        df = df.iloc[top + 1 :].set_axis(df.iloc[top], axis=1).reset_index(drop=True)
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    return df


def keys(prefix: str) -> list[str]:
    return sorted(s["key"] for s in SOURCES if s["key"].startswith(prefix))


def number(series: pd.Series) -> pd.Series:
    """Spanish formatted numbers: '1.234,56 €' -> 1234.56."""
    text = series.astype("string").str.replace(r"[^\d,.\-]", "", regex=True)
    comma = text.str.contains(",", na=False)
    text = text.where(~comma, text.str.replace(".", "", regex=False).str.replace(",", "."))
    return pd.to_numeric(text, errors="coerce").astype("float64")
