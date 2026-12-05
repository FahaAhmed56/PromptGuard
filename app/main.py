"""PromptGuard web app.   uvicorn app.main:app --reload   →   http://127.0.0.1:8000"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from promptguard.model import Detector  # noqa: E402

detector = Detector.load(str(ROOT / "models" / "promptguard.joblib"))
METRICS = json.loads((ROOT / "outputs" / "metrics.json").read_text())
app = FastAPI(title="PromptGuard", version="1.0.0")


class CheckIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    threshold: float | None = Field(default=None, ge=0, le=1)


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.post("/api/check")
def check(body: CheckIn):
    if body.threshold is not None:
        detector.threshold = body.threshold
    t0 = time.perf_counter()
    v = detector.check(body.text).public()
    v["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return v


@app.get("/api/metrics")
def metrics():
    return {k: METRICS[k] for k in ("model", "rule_baseline", "roc_auc", "train_size", "test_size")}
