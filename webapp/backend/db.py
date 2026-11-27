"""Store diagnosis records in the configured MySQL database or, offline, in SQLite."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import closing

import pymysql

from .config import LOCAL_DB_PATH, MYSQL_CONFIG, MYSQL_SSL_CA, mysql_enabled

_local_lock = threading.Lock()
_local_conn: sqlite3.Connection | None = None


class StorageUnavailable(RuntimeError):
    pass


def backend_name() -> str:
    return "mysql" if mysql_enabled() else "sqlite"


def _sqlite_conn() -> sqlite3.Connection:
    global _local_conn
    if _local_conn is None:
        conn = sqlite3.connect(str(LOCAL_DB_PATH), check_same_thread=False)
        conn.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT, ts TEXT)")
        conn.commit()
        _local_conn = conn
    return _local_conn


def _mysql_conn():
    if not MYSQL_CONFIG["host"] or not MYSQL_CONFIG["user"]:
        raise pymysql.OperationalError("MySQL requires both MYSQL_HOST and MYSQL_USER")
    tls = {"ssl_ca": MYSQL_SSL_CA, "ssl_verify_cert": True, "ssl_verify_identity": True} if MYSQL_SSL_CA else {}
    return pymysql.connect(
        **MYSQL_CONFIG, charset="utf8mb4", autocommit=True,
        connect_timeout=3, read_timeout=4, write_timeout=4, **tls,
    )


def put(key: str, value: str, ts: str) -> None:
    try:
        if mysql_enabled():
            with closing(_mysql_conn()) as conn, conn.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO kv(k,v,ts) VALUES(%s,%s,%s) "
                    "ON DUPLICATE KEY UPDATE v=%s,ts=%s", (key, value, ts, value, ts),
                )
        else:
            with _local_lock:
                conn = _sqlite_conn()
                with conn:
                    conn.execute("INSERT OR REPLACE INTO kv(k,v,ts) VALUES(?,?,?)", (key, value, ts))
    except (pymysql.MySQLError, sqlite3.Error, OSError) as exc:
        raise StorageUnavailable("诊断记录保存失败，请检查存储连接和 kv 表。") from exc


def get(key: str) -> str | None:
    try:
        if mysql_enabled():
            with closing(_mysql_conn()) as conn, conn.cursor() as cursor:
                cursor.execute("SELECT v FROM kv WHERE k=%s", (key,))
                row = cursor.fetchone()
        else:
            with _local_lock:
                row = _sqlite_conn().execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return row[0] if row else None
    except (pymysql.MySQLError, sqlite3.Error, OSError) as exc:
        raise StorageUnavailable("诊断记录读取失败，请检查存储连接和 kv 表。") from exc


def mysql_available() -> bool:
    if not mysql_enabled():
        return False
    try:
        get("evgnn:health")
        return True
    except StorageUnavailable:
        return False
