"""Regression checks using the repository snapshot and an isolated MaaS test double."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend import cache, config, db, maas
from backend.main import app
from backend.data_loader import load_real_data
from backend.schemas import DeviceInfo


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        for module, key, value in (
            (config, "MAAS_ENDPOINT", "https://maas.test/chat/completions"),
            (config, "MAAS_API_KEY", "unit-test-only"), (config, "MAAS_MODEL", "test-model"),
            (config, "MAAS_REQUESTS_PER_MINUTE", 100), (config, "CACHE_TTL_DIAGNOSIS", 300),
            (db, "LOCAL_DB_PATH", Path(self.tmp.name) / "test.db"),
            (db, "_local_conn", None), (db, "mysql_enabled", lambda: False),
            (cache, "redis_enabled", lambda: False),
        ):
            current = patch.object(module, key, value)
            current.start()
            self.addCleanup(current.stop)
        cache._local_store.clear()
        maas._requests.clear()
        self.addCleanup(lambda: db._local_conn and db._local_conn.close())
        self.route = "/api/dashboard/diagnosis"
        self.supply = {"summary": "协议测试", "risk_points": [], "suggestion": "复核峰值步号"}

    def response(self, code=200, content=None):
        return httpx.Response(code, request=httpx.Request("POST", config.MAAS_ENDPOINT),
                              json={"choices": [{"message": {"content": content or json.dumps(self.supply)}}]})

    def test_real_snapshot_and_graph(self):
        data = self.client.get("/api/dashboard/timeseries").json()
        self.assertFalse(data["demo_mode"])
        self.assertEqual(len(data["steps"]), 112)
        self.assertEqual(sum(n["kind"] == "cs" for n in data["graph"]["nodes"]), 25)
        self.assertNotIn("graph", json.loads(config.EVAL_SNAPSHOT_PATH.read_text(encoding="utf-8")))

    def test_model_payload_cache_and_persistence(self):
        with patch.object(maas.httpx, "post", return_value=self.response()) as call:
            first = self.client.post(self.route, json={"text": "峰值"})
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.headers["X-Cache"], "MISS")
            self.assertEqual(first.headers["X-Cache-Backend"], "memory")
            result = first.json()
            self.assertEqual((result["evidence"]["peak_step"], result["evidence"]["peak_power_mw"]), (46, 0.135))
            supplied = json.loads(call.call_args.kwargs["json"]["messages"][-1]["content"])
            self.assertEqual((supplied["focus"], len(supplied["snapshot"]["power_mw"]["gnn"])), ("峰值", 112))
            self.assertNotIn("graph", supplied["snapshot"])
            second = self.client.post(self.route, json={"text": "峰值"})
            self.assertEqual(second.headers["X-Cache"], "HIT")
            self.assertEqual(second.json(), result)
            self.client.post(self.route, json={"text": "另一个问题"})
            self.assertEqual(call.call_count, 2)
        db._local_conn.close()
        db._local_conn = None
        cache._local_store.clear()
        replay = self.client.get(self.route + "/" + result["record_id"])
        self.assertEqual(replay.headers["X-Store-Backend"], "sqlite")
        self.assertEqual(replay.json(), result)

    def test_missing_config_and_bad_requests(self):
        with patch.object(config, "MAAS_API_KEY", ""), patch.object(maas.httpx, "post") as call:
            self.assertEqual(self.client.post(self.route).status_code, 503)
            call.assert_not_called()
        self.assertEqual(self.client.post(self.route, json=[]).status_code, 422)
        self.assertEqual(self.client.post(self.route, json={"text": "a" * 501}).status_code, 422)
        self.assertEqual(self.client.get(self.route + "/00000000-0000-0000-0000-000000000000").status_code, 404)

    def test_source_and_input_changes(self):
        pack = load_real_data(DeviceInfo())
        context, _ = maas.build_context(pack.summary, pack.timeseries)
        before = maas.cache_digest(context, "A")
        pack.timeseries.power["gnn"][0] += 0.01
        changed, _ = maas.build_context(pack.summary, pack.timeseries)
        self.assertNotEqual(before, maas.cache_digest(changed, "A"))
        with patch.object(config, "MAAS_MODEL", "new-version"):
            self.assertNotEqual(before, maas.cache_digest(context, "A"))
        pack.timeseries.price.pop()
        with self.assertRaisesRegex(Exception, "曲线不完整"):
            maas.build_context(pack.summary, pack.timeseries)
        pack.summary.data_source = "real(csv)"
        with self.assertRaisesRegex(Exception, "未载入评估快照"):
            maas.build_context(pack.summary, pack.timeseries)

    def test_upstream_errors_do_not_create_records(self):
        for status, body, expected in [(200, "bad reply", 502), (403, None, 502), (429, None, 429)]:
            with self.subTest(status=status), patch.object(maas.httpx, "post", return_value=self.response(status, body)):
                self.assertEqual(self.client.post(self.route, json={}).status_code, expected)
        self.assertFalse(db.LOCAL_DB_PATH.exists())
        with patch.object(maas.httpx, "post", side_effect=httpx.ReadTimeout("testing")):
            self.assertEqual(self.client.post(self.route).status_code, 504)

    def test_parallel_identical_requests(self):
        with patch.object(maas.httpx, "post", return_value=self.response()) as call:
            with ThreadPoolExecutor(max_workers=4) as pool:
                replies = list(pool.map(lambda _: self.client.post(self.route, json={}), range(4)))
            self.assertEqual(call.call_count, 1)
            self.assertEqual(sorted(r.headers["X-Cache"] for r in replies), ["HIT", "HIT", "HIT", "MISS"])
            self.assertEqual(len({r.json()["record_id"] for r in replies}), 1)

    def test_failed_store_is_not_cached_or_reported_as_cloud(self):
        with patch.object(db, "mysql_enabled", lambda: True), patch.object(
                db, "_mysql_conn", side_effect=OSError("unreachable")), patch.object(
                maas.httpx, "post", return_value=self.response()):
            self.assertFalse(self.client.get("/api/health").json()["mysql"])
            self.assertEqual(self.client.post(self.route).status_code, 503)
        self.assertFalse(cache._local_store)
        self.assertFalse(db.LOCAL_DB_PATH.exists())

    def test_partial_mysql_config_cannot_write_to_sqlite(self):
        with patch.dict(config.MYSQL_CONFIG, host="configured.internal", user=None, password=None), \
                patch.object(db, "mysql_enabled", config.mysql_enabled), patch.object(db.pymysql, "connect") as dial:
            self.assertEqual(db.backend_name(), "mysql")
            self.assertFalse(db.mysql_available())
            with self.assertRaises(db.StorageUnavailable):
                db.put("test", "value", "test")
            dial.assert_not_called()
        self.assertFalse(db.LOCAL_DB_PATH.exists())
