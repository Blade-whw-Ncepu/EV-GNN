"""Cache dashboard data in Redis, with short-lived process memory as a fallback."""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict

import redis

from .config import REDIS_URL, redis_enabled

_logger = logging.getLogger("webapp.cache")
_local_lock = threading.Lock()
_local_store: OrderedDict[str, tuple[float, str]] = OrderedDict()
_LOCAL_MAX = 256
_redis_client = None


def _client():
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(
            REDIS_URL, decode_responses=True, socket_connect_timeout=2, socket_timeout=2,
        )
    return _redis_client


def redis_available() -> bool:
    if not redis_enabled():
        return False
    try:
        return bool(_client().ping())
    except (redis.RedisError, OSError, ValueError):
        return False


def read(key: str) -> tuple[str | None, str]:
    if redis_enabled():
        try:
            return _client().get(key), "redis"
        except (redis.RedisError, OSError, ValueError) as exc:
            _logger.warning("Redis GET failed (%s); using memory", type(exc).__name__)
    with _local_lock:
        item = _local_store.pop(key, None)
        if item is not None and item[0] > time.monotonic():
            _local_store[key] = item
            return item[1], "memory"
        return None, "memory"


def get(key: str) -> str | None:
    return read(key)[0]


def setex(key: str, ttl: int, value: str) -> None:
    if ttl <= 0:
        return
    if redis_enabled():
        try:
            _client().setex(key, ttl, value)
            return
        except (redis.RedisError, OSError, ValueError) as exc:
            _logger.warning("Redis SETEX failed (%s); using memory", type(exc).__name__)
    with _local_lock:
        _local_store[key] = (time.monotonic() + ttl, value)
        _local_store.move_to_end(key)
        while len(_local_store) > _LOCAL_MAX:
            _local_store.popitem(last=False)
