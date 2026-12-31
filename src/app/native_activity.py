"""Live caller activity for Docker Model Runner, from its request recorder (GET /engines/requests).

Model Runner records each inference request with its start time, User-Agent, status and, once finished, the
response. llama.cpp responses (streamed ones are recorded aggregated) carry `timings`, from which rates and
latency are derived. Other engines report token counts only, so rates and latency cover timed requests only.
Model Runner exposes no KV-cache usage, queue depth or client addresses; those are reported as unavailable.
Kept in memory only (15 minutes), like the CUDA sampler.
"""
from __future__ import annotations

import json
import math
import time
from threading import Lock

import httpx

from . import model_runner
from .activity import INTERVAL, RECENT, WINDOW

UNAVAILABLE = {
    "kv_cache": "Model Runner does not expose KV-cache use.",
    "queue": "Model Runner does not expose queued requests.",
    "client_address": "Model Runner records the User-Agent, not the caller's address.",
}
AGENTS = (  # (User-Agent prefix or substring, label); first match wins
    ("vllm-hub", "vLLM Hub"),
    ("copilot", "GitHub Copilot"),
    ("vscode", "VS Code"),
    ("openai/python", "OpenAI Python SDK"),
    ("openai/js", "OpenAI JS SDK"),
    ("docker-model", "docker model CLI"),
    ("curl/", "curl"),
)

_lock = Lock()


class _State:
    def __init__(self, key: str | None = None, started: float | None = None):
        self.key, self.started = key, started
        self.serving = False
        self.sampled_at = 0.0
        self.records: dict[str, dict] = {}
        self.noted: set[str] = set()
        self.counted: set[str] = set()
        self.callers: dict[str, dict] = {}
        self.totals = {"requests": 0, "errors": 0, "prompt_tokens": 0, "cached_tokens": 0, "generation_tokens": 0,
                       "timed": 0, "prompt_ms": 0.0, "gen_ms": 0.0, "timed_gen_tokens": 0,
                       "timed_prompt_tokens": 0}


_state = _State()


def reset() -> None:
    global _state
    with _lock:
        _state = _State()


def label(agent: str) -> str:
    low = agent.lower()
    for needle, name in AGENTS:
        if low.startswith(needle) or needle in low:
            return name
    return agent.split("/", 1)[0].strip() or "Unknown client"


def _start(rec: dict) -> float:
    """Model Runner ids end in a nanosecond start time; `timestamp` is whole seconds."""
    ts = float(rec.get("timestamp") or 0)
    try:
        precise = int(str(rec.get("id", "")).rsplit("_", 1)[1]) / 1e9
    except (IndexError, ValueError):
        return ts
    return precise if abs(precise - ts) < 2 else ts


def _int(value) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else 0


def parse(rec: dict) -> dict | None:
    """A slim record without prompt or completion text, or None for the hub's own preload."""
    try:
        body = json.loads(rec.get("request") or "{}")
    except ValueError:
        body = {}
    if isinstance(body, dict) and body.get("messages") == [] and not body.get("prompt"):
        return None  # X-Preload-Only warm-up issued by Run
    agent = (rec.get("user_agent") or "").strip()
    out = {
        "id": rec.get("id") or f"{rec.get('timestamp')}-{agent}", "t": round(_start(rec), 3),
        "method": rec.get("method") or "POST", "path": (rec.get("url") or "").split("?")[0],
        "status": _int(rec.get("status_code")), "client": agent or "unknown", "label": label(agent),
        "done": bool(rec.get("response")),
    }
    if not out["done"]:
        return out
    try:
        resp = json.loads(rec["response"])
    except ValueError:
        resp = {}
    resp = resp if isinstance(resp, dict) else {}
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
    cached = _int(timings.get("cache_n"))
    if timings:
        prompt, gen = _int(timings.get("prompt_n")) + cached, _int(timings.get("predicted_n"))
    else:
        prompt, gen = _int(usage.get("prompt_tokens")), _int(usage.get("completion_tokens"))
    out.update(prompt_tokens=prompt, cached_tokens=cached, gen_tokens=gen)
    prompt_ms, gen_ms = timings.get("prompt_ms"), timings.get("predicted_ms")
    if isinstance(prompt_ms, (int, float)) and isinstance(gen_ms, (int, float)) and prompt_ms >= 0 and gen_ms >= 0:
        out.update(prompt_ms=float(prompt_ms), gen_ms=float(gen_ms),
                   duration_s=round((prompt_ms + gen_ms) / 1000, 3),
                   gen_tps=round(gen * 1000 / gen_ms, 1) if gen_ms else None)
    return out


def _caller(s: _State, r: dict) -> dict:
    return s.callers.setdefault(r["client"], {
        "client": r["client"], "label": r["label"], "requests": 0, "errors": 0, "first_seen": r["t"],
    })


def _note(s: _State, r: dict) -> None:
    c = _caller(s, r)
    c["requests"] += 1
    c["last_seen"] = max(c.get("last_seen", 0), r["t"])
    c["last_path"] = r["path"]


def _count(s: _State, r: dict) -> None:
    t = s.totals
    if r["status"] >= 400:
        _caller(s, r)["errors"] += 1
        t["errors"] += 1
        return
    t["requests"] += 1
    t["prompt_tokens"] += r.get("prompt_tokens", 0)
    t["cached_tokens"] += r.get("cached_tokens", 0)
    t["generation_tokens"] += r.get("gen_tokens", 0)
    if "gen_ms" in r:
        t["timed"] += 1
        t["prompt_ms"] += r["prompt_ms"]
        t["gen_ms"] += r["gen_ms"]
        t["timed_gen_tokens"] += r["gen_tokens"]
        t["timed_prompt_tokens"] += r["prompt_tokens"]


def ingest(s: _State, records: list[dict], now: float) -> None:
    current = set()
    for raw in records:
        r = parse(raw)
        if r is None or (s.started and r["t"] < s.started - 1):
            continue
        current.add(r["id"])
        s.records[r["id"]] = r
        if r["id"] not in s.noted:
            s.noted.add(r["id"])
            _note(s, r)
        if (r["done"] or r["status"] >= 400) and r["id"] not in s.counted:
            s.counted.add(r["id"])
            _count(s, r)
    # Model Runner keeps a bounded buffer: forget ids it has dropped, and finished records past the window.
    s.noted &= current
    s.counted &= current
    s.records = {k: r for k, r in s.records.items()
                 if k in current and (not r["done"] or r["t"] + r.get("duration_s", 0) >= now - WINDOW)}
    s.serving, s.sampled_at = True, now


def sample(now: float | None = None) -> None:
    global _state
    now = now or time.time()
    model = model_runner.selected_model()
    if not model:
        reset()
        return
    try:
        runtime = model_runner.status()
    except (httpx.HTTPError, RuntimeError, ValueError, OSError):
        with _lock:
            _state.serving = False
        return
    if not runtime["ready"]:
        reset()
        return
    startup = runtime.get("container_id") or model
    try:
        records = model_runner.recorded_requests(model)
    except (httpx.HTTPError, RuntimeError, ValueError, OSError):
        with _lock:
            _state.serving = False
        return
    with _lock:
        if _state.key != startup:
            _state = _State(startup, model_runner.selected_started())
        ingest(_state, records, now)


def loop() -> None:
    while True:
        try:
            sample()
        except Exception:
            pass
        time.sleep(INTERVAL)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def history(records: list[dict], now: float, since: float | None) -> list[dict]:
    """Per-interval rates, spreading each timed request's prompt and decode tokens over its own timings."""
    end = math.floor(now / INTERVAL) * INTERVAL
    start = max(end - WINDOW, math.floor((since or end - WINDOW) / INTERVAL) * INTERVAL)
    timed = [r for r in records if "gen_ms" in r and r["status"] < 400]
    out = []
    b0 = start
    while b0 < end:
        b1 = b0 + INTERVAL
        prompt = gen = 0.0
        speeds = []
        for r in timed:
            p0 = r["t"]
            p1 = p0 + r["prompt_ms"] / 1000
            g1 = p1 + r["gen_ms"] / 1000
            if r["prompt_ms"]:
                prompt += (r["prompt_tokens"] - r["cached_tokens"]) * _overlap(b0, b1, p0, p1) / (p1 - p0)
            if r["gen_ms"]:
                gen += r["gen_tokens"] * _overlap(b0, b1, p1, g1) / (g1 - p1)
            if b0 <= g1 < b1 and r.get("gen_tps") is not None:
                speeds.append(r["gen_tps"])
        running = sum(1 for r in records if r["t"] < b1 and (
            not r["done"] or r["t"] + r.get("duration_s", 0) >= b0))
        out.append({"t": round(b1, 1), "prompt_tps": round(prompt / INTERVAL, 1), "gen_tps": round(gen / INTERVAL, 1),
                    "running": running, "decode_tps": round(sum(speeds) / len(speeds), 1) if speeds else None})
        b0 = b1
    return out


def snapshot() -> dict:
    with _lock:
        s = _state
        now = time.time()
        if not s.serving or now - s.sampled_at > INTERVAL * 3:
            return {"serving": False, "interval": INTERVAL, "backend": "model-runner"}
        records = list(s.records.values())
        t = dict(s.totals)
        callers = sorted((dict(c) for c in s.callers.values()), key=lambda c: -c["last_seen"])
        started = s.started
    hist = history(records, now, started)
    last = hist[-1] if hist else {}
    timed = t["timed"]
    prompt_total = t["prompt_tokens"]
    recent = sorted(records, key=lambda r: -r["t"])[:RECENT]
    return {
        "serving": True, "backend": "model-runner", "interval": INTERVAL, "window": WINDOW, "now": now,
        "since": started,
        "current": {
            "running": sum(1 for r in records if not r["done"] and r["status"] < 400),
            "waiting": None, "kv_cache": None,
            "gen_tps": last.get("gen_tps", 0.0), "prompt_tps": last.get("prompt_tps", 0.0),
        },
        "totals": {
            "requests": t["requests"], "errors": t["errors"],
            "prompt_tokens": prompt_total, "generation_tokens": t["generation_tokens"],
            "timed_requests": timed,
            "avg_prompt_s": round(t["prompt_ms"] / timed / 1000, 3) if timed else None,
            "avg_latency_s": round((t["prompt_ms"] + t["gen_ms"]) / timed / 1000, 3) if timed else None,
            "avg_gen_tps": round(t["timed_gen_tokens"] * 1000 / t["gen_ms"], 1) if t["gen_ms"] else None,
            "prefix_cache_hit": (round(t["cached_tokens"] / t["timed_prompt_tokens"], 4)
                                 if t["timed_prompt_tokens"] else None),
        },
        "history": hist,
        "callers": callers,
        "recent": [{k: r[k] for k in ("t", "client", "label", "method", "path", "status", "done")}
                   | {k: r[k] for k in ("gen_tokens", "gen_tps", "duration_s") if k in r} for r in recent],
        "metrics_url": None,
        "unavailable": UNAVAILABLE,
    }
