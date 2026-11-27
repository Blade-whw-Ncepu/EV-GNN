"""智充图驭 Web 驾驶舱 FastAPI 入口。

路由：
  GET  /api/health
  GET  /api/dashboard/summary
  GET  /api/dashboard/timeseries
  GET  /api/dashboard/actions
  POST /api/dashboard/diagnosis
  GET  /                      (静态托管 frontend/index.html)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import cache, config, db, maas
from .config import CACHE_TTL_SUMMARY, CACHE_TTL_TIMESERIES
from .device_probe import probe_device
from .schemas import (
    HealthResponse, SummaryResponse, TimeseriesResponse, ActionsResponse,
    DiagnosisRequest, DiagnosisResponse,
)
from .data_loader import load_real_data
from .demo_data import build_demo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
_logger = logging.getLogger("webapp")

app = FastAPI(
    title="智充图驭 Web 驾驶舱",
    description="大规模电动汽车智能充电调度云平台可视化大盘",
    version="1.0.0",
)

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_bundle():
    """优先真实数据，回退演示数据。返回 (summary, timeseries, actions, demo_mode)。"""
    device = probe_device()
    real = load_real_data(device)
    if real is not None:
        _logger.info("data source: real (demo_mode=false)")
        return real.summary, real.timeseries, real.actions, False
    demo = build_demo(device)
    _logger.info("data source: demo (demo_mode=true)")
    return demo.summary, demo.timeseries, demo.actions, True


@app.get("/api/health", response_model=HealthResponse)
def health():
    device = probe_device()
    return HealthResponse(
        status="ok",
        device=device,
        demo_mode=not _has_real_data(),
        mysql=db.mysql_available(),
        redis=cache.redis_available(),
        ts=_now(),
    )


def _has_real_data() -> bool:
    device = probe_device()
    return load_real_data(device) is not None


@app.get("/api/dashboard/summary", response_model=SummaryResponse)
def dashboard_summary():
    cached = cache.get("summary")
    if cached:
        return JSONResponse(content=json.loads(cached))
    summary, _, _, _ = _load_bundle()
    payload = summary.model_dump()
    cache.setex("summary", CACHE_TTL_SUMMARY, json.dumps(payload, ensure_ascii=False))
    return summary


@app.get("/api/dashboard/timeseries", response_model=TimeseriesResponse)
def dashboard_timeseries():
    cached = cache.get("timeseries")
    if cached:
        return JSONResponse(content=json.loads(cached))
    _, timeseries, _, _ = _load_bundle()
    payload = timeseries.model_dump()
    cache.setex("timeseries", CACHE_TTL_TIMESERIES,
                json.dumps(payload, ensure_ascii=False))
    return timeseries


@app.get("/api/dashboard/actions", response_model=ActionsResponse)
def dashboard_actions():
    cached = cache.get("actions")
    if cached:
        return JSONResponse(content=json.loads(cached))
    _, _, actions, _ = _load_bundle()
    payload = actions.model_dump()
    cache.setex("actions", CACHE_TTL_SUMMARY,
                json.dumps(payload, ensure_ascii=False))
    return actions


# The ECS launcher uses one worker. Serialize identical requests until the record is durable.
_diagnosis_locks = [Lock() for _ in range(32)]


@app.exception_handler(db.StorageUnavailable)
async def storage_error(request: Request, exc: db.StorageUnavailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.post("/api/dashboard/diagnosis", response_model=DiagnosisResponse)
def dashboard_diagnosis(response: Response, payload: DiagnosisRequest | None = None):
    if not maas.configured():
        raise HTTPException(503, "尚未配置华为云 MaaS。请在服务端设置 HTTPS 调用地址、模型名和密钥。")
    summary, curves, _, _ = _load_bundle()
    context, evidence = maas.build_context(summary, curves)
    focus = payload.text.strip() if payload else ""
    digest = maas.cache_digest(context, focus)
    cache_key = "evgnn:diagnosis:v1:" + digest
    with _diagnosis_locks[int(digest[:2], 16) % len(_diagnosis_locks)]:
        started = perf_counter()
        cached_id, cache_backend = cache.read(cache_key)
        cache_ms = (perf_counter() - started) * 1000
        response.headers["X-Cache-Backend"] = cache_backend
        response.headers["X-Store-Backend"] = db.backend_name()
        response.headers["Cache-Control"] = "no-store"
        response.headers["Server-Timing"] = f"cache;dur={cache_ms:.3f}"
        if cached_id:
            saved = db.get("diagnosis:" + cached_id)
            if saved:
                response.headers["X-Cache"] = "HIT"
                return DiagnosisResponse.model_validate_json(saved)
        result = maas.diagnose(context, focus)
        record = DiagnosisResponse(
            **result.model_dump(), backend="maas", model=config.MAAS_MODEL,
            record_id=str(uuid4()), evidence=evidence, ts=_now(),
        )
        db.put("diagnosis:" + record.record_id, record.model_dump_json(), record.ts)
        cache.setex(cache_key, config.CACHE_TTL_DIAGNOSIS, record.record_id)
        response.headers["X-Cache"] = "MISS"
        return record


@app.get("/api/dashboard/diagnosis/{record_id}", response_model=DiagnosisResponse)
def read_diagnosis(record_id: UUID, response: Response):
    started = perf_counter()
    value = db.get("diagnosis:" + str(record_id))
    response.headers["Server-Timing"] = f"storage;dur={(perf_counter() - started) * 1000:.3f}"
    response.headers["X-Store-Backend"] = db.backend_name()
    response.headers["Cache-Control"] = "no-store"
    if value is None:
        raise HTTPException(404, "找不到这条诊断记录。")
    return DiagnosisResponse.model_validate_json(value)


if _FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    idx = _FRONTEND_DIR / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return HTMLResponse("<h1>frontend/index.html missing</h1>", status_code=503)


@app.on_event("startup")
async def _startup():
    device = probe_device()
    _logger.info("device: %s (%s)", device.type, device.label)
    _logger.info("diagnosis storage: %s; Redis configured: %s; MaaS configured: %s",
                 db.backend_name(), config.redis_enabled(), maas.configured())
    _logger.info("frontend dir: %s (exists=%s)", _FRONTEND_DIR, _FRONTEND_DIR.exists())
