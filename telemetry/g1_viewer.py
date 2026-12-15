#!/usr/bin/env python3
"""Loopback-only trajectory viewer. No robot client or motion endpoint."""

import argparse
import contextlib
import json
import mimetypes
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import g1_guard as guard
from build_trace import Recording

HERE = Path(__file__).resolve().parent


class Viewer:
    def __init__(self, root=None, thread=None, directory=HERE):
        self.fixed, self.thread, self.directory = root.resolve() if root else None, thread, directory.resolve()
        self.lock = threading.Lock()
        self.run = self.data = self.version = None
        self.images = set()
        self.revision = 0
        self.next_scan = 0

    def select(self):
        if self.fixed:
            return self.fixed
        if time.monotonic() < self.next_scan and self.run:
            return self.run.root
        self.next_scan = time.monotonic() + 1
        candidates = []
        for path in self.directory.glob("g1-*/status.json"):
            try:
                s = guard.read(path)
                if (
                    s.get("ticks")
                    and s.get("context_id")
                    and (path.parent / "ticks.jsonl").is_file()
                    and not path.parent.is_symlink()
                ):
                    candidates.append((s["start_ns"], path.parent))
            except ValueError, KeyError, OSError:
                continue
        return max(candidates)[1] if candidates else None

    def refresh(self):
        root = self.select()
        if not root:
            raise ValueError("Waiting for a recording")
        if not self.run or self.run.root != root:
            self.run, self.data, self.version = Recording(root), None, None
            self.images.clear()
        status = guard.read(root / "status.json")
        version = tuple(
            p.stat().st_size if p.exists() else 0
            for p in (root / (n + ".jsonl") for n in ("ticks", "steps", "events", "camera", "outcomes"))
        )
        if version != self.version:
            self.data = self.run.refresh()
            self.images = {path for _, path in self.data["frames"]}
            self.revision += 1
            self.version = version
        live = status.get("state") == "recording" and guard.fresh(status.get("last_tick_ns", 0), 1.5)
        pause = guard.state() if live else {}
        return {
            "run": root.name,
            "live": live,
            "rev": self.revision,
            "chat": bool(self.thread),
            "state": status.get("state"),
            "active": status.get("active", []),
            "queued": status.get("queued", []),
            "paused": pause.get("latched", False),
            "reason": pause.get("reason") or status.get("fault") or status.get("hold"),
            "view": guard.fault(root) if live else None,
        }

    def feed(self, params):
        with self.lock:
            meta = self.refresh()
            if params.get("run") != meta["run"]:
                return dict(meta, reset=True)
            if str(self.revision) == params.get("rev"):
                return meta
            start = int(params.get("rows", 0))
            if not 0 <= start <= len(self.data["rows"]):
                return dict(meta, reset=True)
            return dict(meta, data=dict(self.data, rows=self.data["rows"][start:]))

    def page(self):
        with self.lock:
            try:
                meta = self.refresh()
            except ValueError:
                return b'<!doctype html><meta http-equiv="refresh" content="2"><p>Waiting for G1 telemetry...</p>'
            template = (HERE / "trace.html").read_text()
            template = template.replace("/*LIVE*/", "const meta=" + safe(meta) + ";\n" + (HERE / "live.js").read_text())
            return template.replace("/*DATA*/", safe(self.data)).encode()

    def asset(self, name):
        if name in ("fonts/geist-latin.woff2", "fonts/geist-mono-latin.woff2"):
            return (HERE / name).read_bytes()
        with self.lock:
            if (
                not self.run
                or name not in self.images
                or not re.fullmatch(r"(frames|views/[0-9]+)/head-rgb-[a-zA-Z0-9_-]+\.jpg", name)
            ):
                raise FileNotFoundError
            file = self.run.root / name
            if not file.resolve().is_relative_to(self.run.root):
                raise FileNotFoundError
            return file.read_bytes()

    def chat(self, message=None):
        if not self.thread:
            raise FileNotFoundError
        if message is None:
            cmd = ["t3", "thread", "show", self.thread, "--messages", "12", "--json"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=6, check=True)
            doc = json.loads(result.stdout)
            return {
                "status": doc["thread"]["status"],
                "messages": [
                    {"role": r["role"], "text": r["text"][-3000:]}
                    for r in doc["messages"]
                    if r["role"] in ("user", "assistant") and r.get("text")
                ],
            }
        text = message["text"].strip()
        if not text or len(text) > 2000:
            raise ValueError
        with self.lock:
            meta = self.refresh()
            if meta["run"] != message["run"]:
                raise ValueError
            label = "Live" if meta["live"] and message.get("following") else "Replay"
            stamp = min(max(float(message["time"]), 0), self.data["rows"][-1][0])
            context = f"[G1 viewer · {label} · {meta['run']} · {stamp:.2f}s]"
        subprocess.run(
            ["t3", "thread", "send", self.thread, "-", "--json"],
            input=context + "\n" + text,
            capture_output=True,
            text=True,
            timeout=12,
            check=True,
        )
        return {"sent": True}


def safe(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, code, body, content="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def handle_view(self, post=False):
        host = "127.0.0.1:" + str(self.server.server_port)
        navigation = not post and self.path == "/" and self.headers.get("Sec-Fetch-Mode") == "navigate"
        if self.headers.get("Host") != host or (self.headers.get("Sec-Fetch-Site") == "cross-site" and not navigation):
            return self.respond(403, b"{}")
        url = urlsplit(self.path)
        app = self.server.viewer
        try:
            if post:
                if (
                    url.path != "/chat"
                    or self.headers.get("Origin") != "http://" + host
                    or self.headers.get("Content-Type") != "application/json"
                    or self.headers.get("X-G1") != "steer"
                ):
                    return self.respond(403, b"{}")
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 12000:
                    raise ValueError
                data = app.chat(json.loads(self.rfile.read(n)))
            elif url.path == "/":
                return self.respond(200, app.page(), "text/html; charset=utf-8")
            elif url.path == "/feed":
                data = app.feed({k: v[0] for k, v in parse_qs(url.query).items()})
            elif url.path == "/chat":
                data = app.chat()
            else:
                return self.respond(
                    200, app.asset(url.path[1:]), mimetypes.guess_type(url.path)[0] or "application/octet-stream"
                )
            self.respond(200, safe(data).encode())
        except FileNotFoundError:
            self.respond(404, b"{}")
        except ValueError, KeyError, TypeError, AttributeError:
            self.respond(400, b"{}")
        except subprocess.SubprocessError, OSError:
            self.respond(503, b"{}")

    def do_GET(self):
        self.handle_view()

    def do_POST(self):
        self.handle_view(True)


def options(p):
    p.add_argument(
        "run", nargs="?", type=Path, help="Pin one recording. Otherwise follow the newest run with measurements."
    )
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--thread", help="Enable local chat with one T3 thread")


def serve(a):
    if a.thread and not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9-]+", a.thread):
        raise SystemExit("Invalid thread ID")
    with ThreadingHTTPServer(("127.0.0.1", a.port), Handler) as server:
        server.viewer = Viewer(a.run.resolve() if a.run else None, a.thread)
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    serve(parser.parse_args())
