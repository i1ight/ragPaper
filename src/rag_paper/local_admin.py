"""Same-account CLI transport. No TCP listener, MCP method, or serialized Python objects."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

import click
from filelock import FileLock, Timeout

from rag_paper.config import AppConfig
from rag_paper.logging import logger


class AdminError(click.ClickException):
    pass


OFFLINE = "Library busy or server unavailable. Check the OS account and config, then retry."
BUSY = "Another library write is running. Retry after it finishes."


def _owner(config: AppConfig) -> FileLock:
    # Lock the whole persistence directory: collections also share the manifest.
    return FileLock(str(config.chroma_dir / ".rag-paper-writer.lock"), timeout=0)


@contextmanager
def writer(config: AppConfig, *, optional=False):
    config.chroma_dir.mkdir(parents=True, exist_ok=True)
    lock = _owner(config)
    try:
        lock.acquire()
    except Timeout as exc:
        if not optional:
            raise AdminError("Library already in use by another process.") from exc
        yield False
        return
    try:
        yield True
    finally:
        lock.release()


def _listening(path: Path) -> bool:
    # A second offline CLI may hold the writer lock. Only a live server
    # holds this separate readiness lock, even after an unclean exit.
    try:
        with FileLock(str(path) + ".ready", timeout=0):
            return False
    except Timeout:
        return True


def _channel(config: AppConfig) -> Path:
    # Keep the control channel outside library data, including shared PDF folders.
    base = Path(os.getenv("LOCALAPPDATA") or Path.home()) if os.name == "nt" else Path.home()
    root = base / ".rag-paper-run"
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or (
        os.name != "nt" and (root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077)
    ):
        raise AdminError(f"Private runtime directory required: {root}")
    identity = os.path.normcase(str(config.chroma_dir)).encode()
    return root / (hashlib.sha256(identity).hexdigest() + ".sqlite3")


def _scope(config: AppConfig) -> str:
    # Do not accept configuration, credentials or storage paths from the caller.
    values = [config.chroma.collection, *map(os.path.normcase, config.paper_dirs)]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


class Exchange:
    """One slot per server. Coalesce progress, but wait for explicit prompt replies."""

    def __init__(self, db, job, stop):
        self.db, self.job, self.stop = db, job, stop
        self.latest = None

    def emit(self, state, value):
        if state == "progress":
            self.latest = value
        elif state == "done":
            # Preserve the final frame even when a fast job finishes between polls.
            value = [value, self.latest]
        self.db.execute(
            "UPDATE slot SET state=?, payload=? WHERE job=?",
            (state, json.dumps(value, default=str), self.job),
        )

    def ask(self, kind, data):
        self.emit("prompt", [kind, data])
        deadline = time.monotonic() + 300
        while not self.stop.wait(0.08):
            state, payload = self.db.execute(
                "SELECT state,payload FROM slot WHERE job=?", (self.job,)
            ).fetchone()
            if state == "reply":
                self.emit("running", None)
                return json.loads(payload)
            if state == "cancel" or time.monotonic() > deadline:
                break
        raise ValueError("Confirmation cancelled or timed out.")


def _work(db, stop, handler):
    while not stop.wait(0.1):
        row = db.execute("SELECT job,payload FROM slot WHERE state='queued'").fetchone()
        if not row:
            continue
        job, payload = row
        if not db.execute(
            "UPDATE slot SET state='running' WHERE job=? AND state='queued'", (job,)
        ).rowcount:
            continue
        _dispatch(Exchange(db, job, stop), handler, payload)
        # Do not retain the last request or result while the worker is idle.
        del row, payload


def _dispatch(exchange, handler, payload):
    try:
        exchange.emit("done", handler(json.loads(payload), exchange))
    except Exception as exc:
        logger.warning("admin.failed", error=type(exc).__name__)
        exchange.emit("error", str(exc) or type(exc).__name__)


@contextmanager
def admin_worker(config: AppConfig, handler):
    """Called under the process writer lock. Never replay jobs after a restart."""
    stop = threading.Event()
    path = _channel(config)
    with closing(sqlite3.connect(path, isolation_level=None, check_same_thread=False)) as db:
        db.execute("DROP TABLE IF EXISTS slot")
        db.execute("CREATE TABLE slot(scope TEXT, job TEXT, state TEXT, payload TEXT)")
        db.execute("INSERT INTO slot VALUES(?, '', 'idle', '')", (_scope(config),))

        # Release readiness even if the worker fails while MCP is still running.
        ready = FileLock(str(path) + ".ready", timeout=0, thread_local=False)

        def run():
            try:
                _work(db, stop, handler)
            finally:
                ready.release()
                db.execute("DELETE FROM slot")

        thread = threading.Thread(target=run, name="rag-paper-admin")
        with ready:
            thread.start()
            try:
                yield
            finally:
                stop.set()
                thread.join()


def forward(config: AppConfig, request: dict, *, prompt=None, progress=None):
    """Only the local CLI uses this channel. A crash cannot cause automatic retries."""
    path = _channel(config)
    if not path.is_file() or not _listening(path):
        raise AdminError(OFFLINE)
    try:
        with (
            FileLock(str(path) + ".client", timeout=0),
            closing(
                sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None)
            ) as db,
        ):
            return _exchange(config, path, db, request, prompt, progress)
    except Timeout as exc:
        raise AdminError(BUSY) from exc
    except sqlite3.Error as exc:
        raise AdminError(f"Local admin channel unavailable: {exc}") from exc


def _exchange(config, path, db, request, prompt, progress):
    job = uuid4().hex
    if not db.execute(
        "UPDATE slot SET job=?,state='queued',payload=? WHERE scope=? "
        "AND state IN ('idle','done','error')",
        (job, json.dumps(request), _scope(config)),
    ).rowcount:
        row = db.execute("SELECT scope FROM slot").fetchone()
        if not row or row[0] != _scope(config):
            raise AdminError(
                "No matching server. Check collection, paper roots and working directory."
            )
        raise AdminError(BUSY)
    last = None
    check = time.monotonic() + 1
    try:
        click.echo("Using the running rag-paper server.", err=True)
        while True:
            row = db.execute("SELECT state,payload FROM slot WHERE job=?", (job,)).fetchone()
            if not row:
                raise AdminError("Server stopped or restarted. Check index status before retrying.")
            state, payload = row
            if state == "done":
                result, final = json.loads(payload)
                if progress and final and last != final:
                    progress(final)
                return result
            if state == "error":
                raise AdminError(json.loads(payload))
            if state == "prompt":
                answer = prompt(*json.loads(payload))
                db.execute(
                    "UPDATE slot SET state='reply',payload=? WHERE job=? AND state='prompt'",
                    (json.dumps(answer), job),
                )
            if state == "progress" and progress:
                event = json.loads(payload)
                if last != event:
                    progress(event)
                    last = event
            if time.monotonic() >= check:
                if not _listening(path):
                    raise AdminError(OFFLINE)
                check = time.monotonic() + 1
            time.sleep(0.06)
    finally:
        # Never abandon a prompt or replay an unclaimed request. An import that
        # has already started finishes even when its client disconnects.
        db.execute("UPDATE slot SET state='cancel' WHERE job=? AND state='prompt'", (job,))
        db.execute(
            "UPDATE slot SET state='idle', payload='' WHERE job=? AND state IN ('queued','done','error')",
            (job,),
        )
