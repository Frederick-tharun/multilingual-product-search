"""HTTP service for the ranker (FastAPI).

POST /rank     rank candidate products for a query
GET  /health   liveness and which model is loaded
GET  /metrics  Prometheus text format: request counts, latency histogram, label mix

Every request is also appended to a JSON-lines log that ``prodsearch.monitor`` compares
with the offline reference to detect drift.

Run: ``uvicorn prodsearch.serve:app --port 8000``
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .config import ART_DIR
from .text import tokenize

LATENCY_BUCKETS_MS = (5, 10, 25, 50, 100, 250, 500, 1000)


class Product(BaseModel):
    product_id: str
    title: str
    brand: str = ""
    color: str = ""
    bullets: str = ""


class RankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    locale: Literal["us", "es", "jp"]
    products: list[Product] = Field(min_length=1, max_length=200)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: dict[str, int] = {}
        self.errors = 0
        self.latency_counts = [0] * (len(LATENCY_BUCKETS_MS) + 1)
        self.latency_sum = 0.0
        self.labels: dict[str, int] = {}

    def observe(self, locale: str, ms: float, top_label: str) -> None:
        with self.lock:
            self.requests[locale] = self.requests.get(locale, 0) + 1
            self.latency_sum += ms
            i = next((i for i, b in enumerate(LATENCY_BUCKETS_MS) if ms <= b), len(LATENCY_BUCKETS_MS))
            self.latency_counts[i] += 1
            self.labels[top_label] = self.labels.get(top_label, 0) + 1

    def render(self) -> str:
        with self.lock:
            lines = ["# TYPE rank_requests_total counter"]
            lines += [f'rank_requests_total{{locale="{k}"}} {v}' for k, v in sorted(self.requests.items())]
            lines += ["# TYPE rank_errors_total counter", f"rank_errors_total {self.errors}",
                      "# TYPE rank_latency_ms histogram"]
            cum = 0
            for b, c in zip(list(LATENCY_BUCKETS_MS) + ["+Inf"], self.latency_counts):
                cum += c
                lines.append(f'rank_latency_ms_bucket{{le="{b}"}} {cum}')
            lines += [f"rank_latency_ms_sum {self.latency_sum:.3f}", f"rank_latency_ms_count {cum}",
                      "# TYPE rank_top_label_total counter"]
            lines += [f'rank_top_label_total{{label="{k}"}} {v}' for k, v in sorted(self.labels.items())]
            return "\n".join(lines) + "\n"


def create_app(ranker=None, log_path: Path | None = None) -> FastAPI:
    state: dict = {"ranker": ranker, "metrics": Metrics()}
    log_path = log_path or Path(os.environ.get("PRODSEARCH_LOG", ART_DIR / "serving_log.jsonl"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["ranker"] is None:
            from .ranker import Ranker
            state["ranker"] = Ranker()
        yield

    app = FastAPI(title="Multilingual product search ranker", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        r = state["ranker"]
        return {"status": "ok" if r is not None else "loading", "mode": getattr(r, "mode", None)}

    @app.post("/rank")
    def rank(req: RankRequest):
        t0 = time.perf_counter()
        try:
            ranked = state["ranker"].rank(req.query, req.locale, [p.model_dump() for p in req.products])
        except Exception as exc:  # pragma: no cover - surfaced to the client
            state["metrics"].errors += 1
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        ms = (time.perf_counter() - t0) * 1000
        top = ranked[0]
        state["metrics"].observe(req.locale, ms, top["predicted_label"])
        record = {"ts": time.time(), "locale": req.locale, "query_len": len(tokenize(req.query)),
                  "n_candidates": len(req.products), "top_score": top["score"],
                  "top_p_exact": top["p_exact"], "latency_ms": round(ms, 3)}
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass
        return {"query": req.query, "locale": req.locale, "latency_ms": round(ms, 3), "results": ranked}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return state["metrics"].render()

    return app


app = create_app()
