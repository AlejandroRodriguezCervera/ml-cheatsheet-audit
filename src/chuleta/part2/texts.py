"""Fourteen text questions, four of them in Spanish, and the models that answer them."""

from __future__ import annotations

import gzip
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from torch import nn

from .common import HOME, chosen, keep_classes, linear, metrics, middle_of_the_best, split

RAW = HOME / "text"
POOL = 6_000
TEST = 1_000
TOKENS = 128
BATCH = 16
EPOCHS = 4
MIN_STEPS = 150  # small samples get more passes, so that every fine-tuning takes at least this many steps
ENCODER = "intfloat/multilingual-e5-small"
MODELS = ["dummy", "bayes", "tfidf", "frozen", "finetuned"]
SIZES = [50, 200, 2_000]
C = [0.01, 0.1, 1, 10, 100]

# ------------------------------------------------------------------ data


def _json(name):
    return pd.read_json(RAW / name, lines=True)


def _first(categories) -> str:
    """Main field of a paper: "hep-ph" or "math" out of "math.CO cs.DM"."""
    joined = categories if isinstance(categories, str) else " ".join(categories)
    return joined.split()[0].split(".")[0]


def _arxiv():
    rows = []
    with gzip.open(RAW / "arxiv.gz", "rt") as lines:
        try:
            for line in lines:
                d = json.loads(line)
                rows.append((d["title"] + ". " + d["abstract"], _first(d["categories"])))
        except (EOFError, json.JSONDecodeError):
            pass  # only the first 60 MB were downloaded, so the file ends in the middle of a paper
    return pd.DataFrame(rows, columns=["text", "label"])


def _complaints():
    d = pd.read_parquet(RAW / "cfpb.parquet", columns=["Product", "Consumer complaint narrative"]).dropna()
    # The agency renamed its categories over the years; the old and the new names are the same product.
    same = {"Credit reporting": "reports", "Credit card": "card", "Prepaid": "card", "Bank account": "account",
            "Checking": "account", "Vehicle": "loan", "Consumer Loan": "loan", "Payday": "payday"}  # fmt: skip
    label = d["Product"].map(lambda p: next((v for k, v in same.items() if p.startswith(k)), p))
    return pd.DataFrame({"text": d["Consumer complaint narrative"], "label": label})


def _contracts():
    from ..sources import keys, read
    from ..tasks import clean

    d = pd.concat([read(k) for k in keys("contratos_")], ignore_index=True)
    return pd.DataFrame({"text": d["OBJETO DEL CONTRATO"].astype("string"), "label": clean(d["TIPO DE CONTRATO"])})


def _columns(d, text, label):
    joined = d[text[0]].fillna("").astype(str)
    for c in text[1:]:
        joined = joined + ". " + d[c].fillna("").astype(str)
    return pd.DataFrame({"text": joined, "label": d[label]})


SOURCES = {
    "wikipedia": lambda: _columns(pd.read_parquet(RAW / "dbpedia.parquet"), ["title", "content"], "label"),
    "banking": lambda: _columns(pd.read_parquet(RAW / "banking.parquet"), ["text"], "label"),
    "assistant_es": lambda: pd.concat(_json(f"massive_{p}.json.gz") for p in ("train", "validation", "test")),
    "toxic": lambda: _json("toxic.jsonl"),
    "finance": lambda: pd.read_csv(RAW / "finance.csv"),
    "medical": lambda: _columns(pd.read_parquet(RAW / "medical.parquet"), ["medical_abstract"], "condition_label"),
    "headlines": lambda: _columns(_json("news.json"), ["headline", "short_description"], "category"),
    "clauses": lambda: _columns(pd.read_parquet(RAW / "ledgar.parquet"), ["text"], "label"),
    "hotels_es": lambda: _columns(pd.read_csv(RAW / "punta.csv"), ["title", "review_text"], "rating"),
    "news_es": lambda: pd.read_parquet(RAW / "esnews.parquet"),
    "complaints": _complaints,
    "games": lambda: _columns(pd.read_csv(RAW / "steam.csv"), ["review"], "voted_up"),
    "papers": _arxiv,
    "contracts_es": _contracts,
}
TASKS = list(SOURCES)


@lru_cache(2)
def load(task: str) -> tuple[np.ndarray, np.ndarray]:
    """At most 6,000 different texts of three words or more, from the ten most frequent classes."""
    path = HOME / "ready" / f"{task}.parquet"
    if not path.exists():
        d = SOURCES[task]()[["text", "label"]].dropna()
        d["text"] = d["text"].astype(str).str.split().str.join(" ")
        d = d[d["text"].str.count(" ") >= 2].drop_duplicates("text")
        rows, y = keep_classes(d["label"].astype(str).to_numpy())
        d = pd.DataFrame({"text": d["text"].to_numpy()[rows], "label": y})
        path.parent.mkdir(parents=True, exist_ok=True)
        d.sample(min(POOL, len(d)), random_state=0).to_parquet(path, index=False)
    d = pd.read_parquet(path)
    return d["text"].to_numpy(dtype=object), d["label"].to_numpy()


# ------------------------------------------------------------------ the pretrained network


def _tokens(texts) -> list[list[int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    return tokenizer(["query: " + t for t in texts], truncation=True, max_length=TOKENS)["input_ids"]


def half():
    """16-bit arithmetic: almost twice as fast on this processor."""
    return torch.autocast("cpu", torch.bfloat16)


def _pad(ids: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    longest = max(map(len, ids))
    x = torch.tensor([i + [1] * (longest - len(i)) for i in ids])
    mask = torch.tensor([[1] * len(i) + [0] * (longest - len(i)) for i in ids])
    return x, mask


class Net(nn.Module):
    def __init__(self, k: int):
        from transformers import AutoModel

        super().__init__()
        self.body = AutoModel.from_pretrained(ENCODER)
        # The table of 250,000 word pieces stays fixed: it is 80 % of the weights and most pieces never appear.
        self.body.embeddings.requires_grad_(False)
        self.head = nn.Linear(self.body.config.hidden_size, k)

    def embed(self, ids):
        x, mask = _pad(ids)
        out = self.body(input_ids=x, attention_mask=mask).last_hidden_state
        return (out * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)

    def forward(self, ids):
        return self.head(nn.functional.dropout(self.embed(ids), 0.1, self.training))


def _in_batches(function, ids: list[list[int]], size: int = 32) -> np.ndarray:
    order = np.argsort([len(i) for i in ids], kind="stable")
    with torch.inference_mode(), half():
        out = torch.cat(
            [function([ids[i] for i in part]).float() for part in np.array_split(order, -(-len(order) // size))]
        )
    return out.numpy()[np.argsort(order, kind="stable")]


def embeddings(task: str) -> np.ndarray:
    path = HOME / "features" / f"{task}-e5.npy"
    if not path.exists():
        net = Net(2).eval()
        out = _in_batches(lambda b: nn.functional.normalize(net.embed(b)), _tokens(load(task)[0]))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    return np.load(path)


def finetune(texts, y, new, k: int, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids, net = _tokens(texts), Net(k)
    per_epoch = -(-len(ids) // BATCH)
    epochs = max(EPOCHS, -(-MIN_STEPS // per_epoch))
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in net.body.parameters() if p.requires_grad], "lr": 5e-5},
            {"params": net.head.parameters(), "lr": 5e-3},
        ],
        weight_decay=0.01,
    )
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-5, 5e-3], total_steps=epochs * per_epoch, pct_start=0.1)
    net.train()
    for _ in range(epochs):
        for rows in np.array_split(rng.permutation(len(ids)), per_epoch):
            with half():
                out = net([ids[i] for i in rows])
            loss = nn.functional.cross_entropy(out.float(), torch.from_numpy(y[rows]).long())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
    net.eval()
    return _in_batches(net, _tokens(new)).argmax(1)


def job(name: str, model: str) -> list[dict]:
    task, size, seed = name.split("#")
    texts, y = load(task)
    a, b = split(y, int(size), int(seed), TEST)
    k, start = int(y.max()) + 1, time.perf_counter()
    if model == "dummy":
        pred = np.full(len(b), np.bincount(y[a]).argmax())
    elif model == "frozen":
        X = embeddings(task)
        start = time.perf_counter()
        pred = linear(X[a], y[a], int(seed)).predict(X[b])
    elif model == "finetuned":
        pred = finetune(texts[a], y[a], texts[b], k, int(seed))
    else:
        words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", max_features=100_000)
        if model == "bayes":
            pipe, grid = make_pipeline(words, MultinomialNB()), {"multinomialnb__alpha": [0.01, 0.03, 0.1, 0.3, 1]}
        else:
            pipe = make_pipeline(words, LogisticRegression(max_iter=2_000))
            grid = {"logisticregression__C": C}
        pred = chosen(pipe, grid, texts[a], y[a], int(seed)).predict(texts[b])
    info = dict(task=task, rows=int(size), used=len(a), seed=int(seed), classes=k)
    return [
        dict(
            job=name,
            model=model,
            variant="default",
            info=info,
            metrics=metrics(y[b], pred, time.perf_counter() - start),
        )
    ]


CHECK = ["bayes", "tfidf", "frozen"]


def check_job(name: str, model: str) -> list[dict]:
    """Not graded. The plan gave the linear models C <= 100, too little for the frozen network, whose numbers are tiny,
    and settled ties with the smallest C, which answers the commonest class. This repeats them without both problems."""
    task, size, seed = name.split("#")
    texts, y = load(task)
    a, b = split(y, int(size), int(seed), TEST)
    wide, X, start = [1, 10, 100, 1_000, 10_000], texts, time.perf_counter()
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", max_features=100_000)
    if model == "bayes":
        pipe, grid = make_pipeline(words, MultinomialNB()), {"multinomialnb__alpha": [0.01, 0.03, 0.1, 0.3, 1]}
    elif model == "tfidf":
        pipe, grid = make_pipeline(words, LogisticRegression(max_iter=5_000)), {"logisticregression__C": wide}
    else:
        X, pipe, grid = embeddings(task), LogisticRegression(max_iter=5_000), {"C": wide}
    fitted = chosen(pipe, grid, X[a], y[a], int(seed), refit=middle_of_the_best)
    info = dict(task=task, rows=int(size), used=len(a), seed=int(seed), classes=int(y.max()) + 1)
    result = metrics(y[b], fitted.predict(X[b]), time.perf_counter() - start)
    return [dict(job=name, model=model, variant="default", info=info, metrics=result)]


def check_plan() -> list[tuple[str, str]]:
    return [(j, m) for j, m in plan() if m in CHECK]


def plan() -> list[tuple[str, str]]:
    return [(f"{t}#{s}#{r}", m) for s in SIZES for r in range(3 if s <= 200 else 2) for t in TASKS for m in MODELS]
