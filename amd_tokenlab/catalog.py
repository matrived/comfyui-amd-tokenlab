"""Model list, per-model limits and reasoning-effort handling.

The dropdowns are filled from the live ``GET /v1/models`` list when an API key
is available. The fetch runs in a background thread with a short timeout, so
ComfyUI start-up never waits on the network for long; until it finishes (or
when offline / without a key) the built-in list below is used.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from . import LOG_PREFIX

log = logging.getLogger(__name__)

# Levels understood by the API, lowest to highest.
EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Choices shown in the nodes. "auto" sends no reasoning_effort at all, so the
# model uses its own default.
EFFORT_CHOICES = ["auto", "none", "low", "medium", "high", "max"]


@dataclass(frozen=True)
class EffortRule:
    allowed: frozenset
    remap: dict  # requested level -> allowed level


_ALL = frozenset(EFFORT_LEVELS)

EFFORT_RULES = {
    # DeepSeek V4.x and MiniCPM accept every level.
    "deepseek": EffortRule(_ALL, {}),
    "minicpm": EffortRule(_ALL, {}),
    # Qwen4's thinking control has four levels: none (off), low, high and xhigh.
    "qwen4": EffortRule(
        frozenset({"none", "low", "high", "xhigh"}),
        {"minimal": "low", "medium": "low", "max": "xhigh"},
    ),
    # Qwen3.8 rejects "high" (HTTP 400) and only knows none/low/medium/xhigh.
    "qwen3.8": EffortRule(
        frozenset({"none", "low", "medium", "xhigh"}),
        {"minimal": "low", "high": "medium", "max": "xhigh"},
    ),
    # Gemma 4: "high" is accepted; stay at or below it.
    "gemma": EffortRule(
        frozenset({"none", "low", "medium", "high"}),
        {"minimal": "low", "xhigh": "high", "max": "high"},
    ),
}


def effort_family(model_id: str) -> Optional[str]:
    mid = (model_id or "").lower()
    if mid.startswith("deepseek-v4"):
        return "deepseek"
    if mid.startswith("qwen3.8"):
        return "qwen3.8"
    if mid.startswith("qwen4"):
        return "qwen4"
    if mid.startswith("gemma-4") or mid.startswith("gemma 4"):
        return "gemma"
    if mid.startswith("minicpm"):
        return "minicpm"
    return None


@dataclass(frozen=True)
class ModelInfo:
    id: str
    vision: bool
    max_output: Optional[int] = None  # output-token cap, None if unknown
    supports_effort: bool = True


# Built-in list, used when the live list is not available. Order = dropdown order.
STATIC_MODELS: List[ModelInfo] = [
    ModelInfo("DeepSeek-V4.1-Flash", vision=True, max_output=384_000),
    ModelInfo("DeepSeek-V4-Flash", vision=False, max_output=384_000),
    ModelInfo("Qwen3.8-27B", vision=True, max_output=131_072),
    ModelInfo("Qwen4-35B-A3B", vision=True, max_output=262_144),
    ModelInfo("Gemma-4-31B-IT", vision=True, max_output=32_768),
    ModelInfo("MiniCPM-V-4.7-35B-A3B", vision=True, max_output=32_768),
    ModelInfo("MiniCPM-V-4.7-1B", vision=True, max_output=32_768),
    ModelInfo("MiniCPM5-2B", vision=False, max_output=131_072),
]
STATIC_BY_ID = {m.id: m for m in STATIC_MODELS}
_STATIC_ORDER = {m.id: i for i, m in enumerate(STATIC_MODELS)}

MAX_TOKENS_LIMIT = max(m.max_output or 0 for m in STATIC_MODELS)


def resolve_effort(model_id: str, requested: Optional[str], info: Optional[ModelInfo] = None) -> Optional[str]:
    """Map the node's effort choice to the value sent to the API (None = omit)."""
    level = (requested or "auto").strip().lower()
    if level in ("", "auto"):
        return None
    if info is not None and not info.supports_effort:
        return None
    family = effort_family(model_id)
    rule = EFFORT_RULES.get(family) if family else None
    if rule is None or level in rule.allowed:
        return level
    if level in rule.remap:
        return rule.remap[level]
    # Unknown level for a known family: fall back to the closest lower allowed level.
    if level in EFFORT_LEVELS:
        idx = EFFORT_LEVELS.index(level)
        for candidate in reversed(EFFORT_LEVELS[: idx + 1]):
            if candidate in rule.allowed:
                return candidate
    return None


def clamp_max_tokens(model_id: str, requested: int, info: Optional[ModelInfo] = None) -> int:
    requested = max(1, int(requested))
    info = info or STATIC_BY_ID.get(model_id)
    if info is not None and info.max_output:
        return min(requested, info.max_output)
    return requested


def parse_models(payload: dict) -> List[ModelInfo]:
    """Turn a /v1/models response into chat-capable ModelInfo entries.

    Entries whose ``architecture.output_modalities`` does not include "text"
    (for example routing services that output a "decision") are dropped.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []
    out: List[ModelInfo] = []
    seen = set()
    for entry in data:
        if not isinstance(entry, dict):
            continue
        mid = entry.get("id")
        if not isinstance(mid, str) or not mid.strip() or mid in seen:
            continue
        arch = entry.get("architecture") if isinstance(entry.get("architecture"), dict) else {}
        outputs = arch.get("output_modalities")
        if isinstance(outputs, list) and "text" not in outputs:
            continue
        inputs = arch.get("input_modalities")
        static = STATIC_BY_ID.get(mid)
        if isinstance(inputs, list):
            vision = "image" in inputs
        else:
            vision = static.vision if static else False
        params = entry.get("supported_parameters")
        if isinstance(params, list) and params:
            supports_effort = "reasoning_effort" in params
        else:
            supports_effort = True
        max_output = static.max_output if static else None
        out.append(ModelInfo(mid, vision=vision, max_output=max_output, supports_effort=supports_effort))
        seen.add(mid)
    out.sort(key=lambda m: (_STATIC_ORDER.get(m.id, len(_STATIC_ORDER)), m.id.lower()))
    return out


class ModelCatalog:
    """Thread-safe cache of the live model list with a static fallback."""

    def __init__(
        self,
        fetch: Optional[Callable[[], dict]] = None,
        ttl_seconds: float = 900.0,
        first_wait_seconds: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._fetch = fetch
        self._ttl = ttl_seconds
        self._first_wait = first_wait_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._live: Optional[List[ModelInfo]] = None
        self._fetched_at: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        self._waited_once = False

    # -- fetching ---------------------------------------------------------
    def set_fetcher(self, fetch: Optional[Callable[[], dict]]) -> None:
        self._fetch = fetch

    def refresh_now(self) -> bool:
        """Fetch synchronously. Returns True when a live list was stored."""
        if self._fetch is None:
            return False
        try:
            payload = self._fetch()
        except Exception as exc:  # network, auth, JSON ... keep whatever we had
            log.info("%s Could not load the live model list (%s); using the built-in list.", LOG_PREFIX, exc)
            with self._lock:
                self._fetched_at = self._clock()
            return False
        models = parse_models(payload)
        with self._lock:
            self._fetched_at = self._clock()
            if models:
                self._live = models
        if models:
            log.info("%s Loaded %d chat models from the live model list.", LOG_PREFIX, len(models))
            return True
        log.info("%s The live model list was empty; using the built-in list.", LOG_PREFIX)
        return False

    def mark_checked(self) -> None:
        """Record a check without fetching (e.g. no key yet); the next try waits for the TTL."""
        with self._lock:
            self._fetched_at = self._clock()

    def refresh_async(self) -> Optional[threading.Thread]:
        if self._fetch is None:
            return None
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._thread
            thread = threading.Thread(target=self.refresh_now, name="amd-tokenlab-models", daemon=True)
            self._thread = thread
        thread.start()
        return thread

    def _maybe_refresh(self) -> None:
        if self._fetch is None:
            return
        thread = self._thread
        if thread is not None and thread.is_alive() and not self._waited_once:
            # First dropdown request right after start-up: give the start-up fetch
            # a moment to land so the first UI load already shows the live list.
            self._waited_once = True
            thread.join(self._first_wait)
            return
        fetched = self._fetched_at
        if fetched is None or self._clock() - fetched > self._ttl:
            self.refresh_async()

    # -- queries ------------------------------------------------------------
    def models(self, refresh: bool = True) -> List[ModelInfo]:
        if refresh:
            self._maybe_refresh()
        with self._lock:
            live = self._live
        return list(live) if live else list(STATIC_MODELS)

    def is_live(self) -> bool:
        with self._lock:
            return bool(self._live)

    def chat_model_ids(self) -> List[str]:
        return [m.id for m in self.models()]

    def vision_model_ids(self) -> List[str]:
        ids = [m.id for m in self.models() if m.vision]
        return ids or [m.id for m in STATIC_MODELS if m.vision]

    def get(self, model_id: str) -> Optional[ModelInfo]:
        for m in self.models(refresh=False):
            if m.id == model_id:
                return m
        return STATIC_BY_ID.get(model_id)
