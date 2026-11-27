"""Verify a deployed diagnosis using one fresh MaaS call, then measure cache and SQL reads."""
import argparse
import json
import secrets
import statistics
import sys
from datetime import datetime, timezone
from urllib.parse import urlsplit
from uuid import UUID

import httpx


def check(condition, message):
    if not condition:
        raise ValueError(message)


def duration(response, metric):
    for entry in response.headers.get("Server-Timing", "").split(","):
        name, _, value = entry.strip().partition(";dur=")
        if name == metric and value:
            return float(value)
    raise ValueError(f"响应缺少 {metric} 的 Server-Timing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="ECS 公网 HTTP(S) 根地址")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--record-id", type=UUID, help="服务重启后，仅复核已保存的记录")
    args = parser.parse_args()
    check(1 <= args.samples <= 100, "采样数应为 1 至 100")
    parsed = urlsplit(args.url)
    check(parsed.scheme in ("http", "https") and parsed.hostname and not parsed.username
          and not parsed.password and not parsed.query and not parsed.fragment, "请输入不含凭据的 HTTP(S) 服务地址")
    route = "/api/dashboard/diagnosis"
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=75) as client:
        if args.record_id:
            r = client.get(f"{route}/{args.record_id}").raise_for_status()
            check(r.headers.get("X-Store-Backend") == "mysql", "未从 MySQL 读取")
            check(r.json()["record_id"] == str(args.record_id), "记录 ID 不符")
            print(json.dumps({"record_id": str(args.record_id), "store": "mysql", "read_after_restart_ms": duration(r, "storage")}))
            return
        health = client.get("/api/health").raise_for_status().json()
        check(health["demo_mode"] is False and health["mysql"] and health["redis"], "需要真实快照及可访问的 MySQL、Redis")
        ts = client.get("/api/dashboard/timeseries").raise_for_status().json()
        check(ts["demo_mode"] is False and len(ts["steps"]) == 112, "未读到目标 112 步快照")
        focus = {"text": f"请核对本次峰值及配变裕度。验收编号 {secrets.token_hex(6)}"}
        first = client.post(route, json=focus).raise_for_status()
        record = first.json()
        check(first.headers.get("X-Cache") == "MISS" and first.headers.get("X-Cache-Backend") == "redis"
              and first.headers.get("X-Store-Backend") == "mysql", "首次请求未经过预期缓存与存储")
        check(record["backend"] == "maas" and record["evidence"]["steps"] == 112, "诊断来源或步数不符")
        peak = max(ts["power"]["gnn"])
        check(record["evidence"]["peak_power_mw"] == peak and
              record["evidence"]["peak_step"] == ts["steps"][ts["power"]["gnn"].index(peak)], "诊断与功率曲线不符")
        cache_ms, store_ms = [], []
        for _ in range(args.samples):
            hit = client.post(route, json=focus).raise_for_status()
            check(hit.headers.get("X-Cache") == "HIT" and hit.headers.get("X-Cache-Backend") == "redis"
                  and hit.json()["record_id"] == record["record_id"], "未命中同一条 Redis 记录")
            cache_ms.append(duration(hit, "cache"))
            stored = client.get(f'{route}/{record["record_id"]}').raise_for_status()
            check(stored.headers.get("X-Store-Backend") == "mysql" and stored.json() == record, "存储复核失败")
            store_ms.append(duration(stored, "storage"))
        print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "url": args.url, "model": record["model"],
                          "record_id": record["record_id"], "evidence": record["evidence"], "samples": args.samples,
                          "redis_get_median_ms": statistics.median(cache_ms),
                          "mysql_read_with_connection_median_ms": statistics.median(store_ms)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, httpx.HTTPError) as error:
        sys.exit(f"验收未通过：{error}")
