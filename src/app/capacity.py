"""Learns each model's real context capacity from vLLM's startup log, so "auto" context uses all the VRAM."""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

STATE = Path(os.getenv("HUB_STATE_DIR", "/state")) / "capacity.json"
KV_RE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
MARGIN = 0.97  # activation peaks vary a little between runs
_lock = threading.Lock()
_seen: set[str] = set()


def _load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def _key(util: float, mtp: bool) -> str:
    return f"{util:.2f}{'+mtp' if mtp else ''}"


def kv_tokens(model_id: str, util: float, mtp: bool = False) -> int | None:
    """Learned KV capacity. MTP draft layers take some KV space, so they are recorded separately."""
    entry = _load().get(model_id, {})
    tokens = entry.get(_key(util, mtp))
    if tokens:
        return tokens
    other = entry.get(_key(util, not mtp))
    return int(other * 0.9) if other and mtp else other


def record(model_id: str, util: float, tokens: int, mtp: bool = False) -> None:
    with _lock:
        data = _load()
        data.setdefault(model_id, {})[_key(util, mtp)] = tokens
        try:
            STATE.parent.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps(data, indent=1))
        except OSError:
            pass


def learn(container, model_id: str, util: float, mtp: bool = False) -> int | None:
    """Parse the KV capacity from a ready vLLM container's log (once per container)."""
    if container.id in _seen:
        return kv_tokens(model_id, util, mtp)
    m = KV_RE.search(container.logs(tail=4000).decode(errors="replace"))
    if not m:
        return None
    _seen.add(container.id)
    tokens = int(m.group(1).replace(",", ""))
    record(model_id, util, tokens, mtp)
    return tokens


def _config(model_id: str) -> dict | None:
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(model_id, "config.json")
        cfg = json.loads(Path(path).read_text()) if isinstance(path, str) else None
    except Exception:
        return None
    return cfg if isinstance(cfg, dict) else None


def _config_value(model_id: str, key: str) -> int | None:
    cfg = _config(model_id) or {}
    for c in (cfg, cfg.get("text_config") or {}):
        if c.get(key):
            return int(c[key])
    return None


def model_max_len(model_id: str) -> int | None:
    """The model's own maximum positions, from config.json in the local HF cache."""
    return _config_value(model_id, "max_position_embeddings")


def has_mtp(model_id: str) -> bool | None:
    """Whether the checkpoint ships MTP draft heads; None when its config isn't cached."""
    if _config(model_id) is None:
        return None
    return bool(_config_value(model_id, "mtp_num_hidden_layers"))


def fit_context(tokens: int, model_max: int | None) -> int:
    """Largest context (multiple of 1024) that fits the learned KV capacity and the model's limit."""
    ctx = int(tokens * MARGIN) // 1024 * 1024
    if model_max:
        ctx = min(ctx, model_max)
    return max(ctx, 2048)


def auto_context(model_id: str, util: float, maximum: int | None = None, mtp: bool = False) -> int | None:
    tokens = kv_tokens(model_id, util, mtp)
    return fit_context(tokens, maximum if maximum is not None else model_max_len(model_id)) if tokens else None
