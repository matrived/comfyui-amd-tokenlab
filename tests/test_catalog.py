import threading

import pytest

from amd_tokenlab import catalog
from amd_tokenlab.catalog import ModelCatalog, ModelInfo, clamp_max_tokens, parse_models, resolve_effort


# ---------------------------------------------------- reasoning effort ---
@pytest.mark.parametrize(
    "model,requested,expected",
    [
        # auto never sends anything
        ("DeepSeek-V4.1-Flash", "auto", None),
        ("Qwen3.8-27B", "auto", None),
        ("Gemma-4-31B-IT", "auto", None),
        ("DeepSeek-V4.1-Flash", None, None),
        # DeepSeek V4.x accepts the full range
        ("DeepSeek-V4.1-Flash", "none", "none"),
        ("DeepSeek-V4.1-Flash", "high", "high"),
        ("DeepSeek-V4-Flash", "max", "max"),
        ("DeepSeek-V4-Flash", "minimal", "minimal"),
        # Qwen3.8 only knows none / low / medium / xhigh
        ("Qwen3.8-27B", "none", "none"),
        ("Qwen3.8-27B", "low", "low"),
        ("Qwen3.8-27B", "medium", "medium"),
        ("Qwen3.8-27B", "high", "medium"),
        ("Qwen3.8-27B", "max", "xhigh"),
        ("Qwen3.8-27B", "minimal", "low"),
        ("Qwen3.8-27B", "xhigh", "xhigh"),
        ("Qwen4-35B-A3B", "none", "none"),
        ("Qwen4-35B-A3B", "low", "low"),
        ("Qwen4-35B-A3B", "high", "high"),
        ("Qwen4-35B-A3B", "xhigh", "xhigh"),
        ("Qwen4-35B-A3B", "medium", "low"),
        ("Qwen4-35B-A3B", "max", "xhigh"),
        ("Qwen4-35B-A3B", "minimal", "low"),
        # Gemma: stay at or below high
        ("Gemma-4-31B-IT", "high", "high"),
        ("Gemma-4-31B-IT", "max", "high"),
        ("Gemma-4-31B-IT", "xhigh", "high"),
        ("Gemma-4-31B-IT", "minimal", "low"),
        ("Gemma-4-31B-IT", "none", "none"),
        # MiniCPM accepts the full range
        ("MiniCPM-V-4.7-35B-A3B", "max", "max"),
        ("MiniCPM-V-4.7-1B", "high", "high"),
        ("MiniCPM5-2B", "none", "none"),
        # unknown models: pass through unchanged
        ("Some-New-Model", "high", "high"),
    ],
)
def test_resolve_effort(model, requested, expected):
    assert resolve_effort(model, requested) == expected


def test_effort_never_returns_unsupported_level_for_qwen():
    allowed = {"none", "low", "medium", "xhigh"}
    for level in catalog.EFFORT_LEVELS:
        assert resolve_effort("Qwen3.8-27B", level) in allowed


def test_effort_skipped_when_model_says_unsupported():
    info = ModelInfo("X", vision=False, supports_effort=False)
    assert resolve_effort("X", "high", info) is None


def test_node_choices_are_the_documented_ones():
    assert catalog.EFFORT_CHOICES == ["auto", "none", "low", "medium", "high", "max"]


# ---------------------------------------------------------- max tokens ---
@pytest.mark.parametrize(
    "model,cap",
    [
        ("DeepSeek-V4.1-Flash", 384_000),
        ("DeepSeek-V4-Flash", 384_000),
        ("Qwen3.8-27B", 131_072),
        ("Qwen4-35B-A3B", 262_144),
        ("Gemma-4-31B-IT", 32_768),
        ("MiniCPM-V-4.7-35B-A3B", 32_768),
        ("MiniCPM-V-4.7-1B", 32_768),
        ("MiniCPM5-2B", 131_072),
    ],
)
def test_clamp_max_tokens(model, cap):
    assert clamp_max_tokens(model, 1_000_000) == cap
    assert clamp_max_tokens(model, 1000) == 1000


def test_clamp_unknown_model_untouched():
    assert clamp_max_tokens("Unknown", 500_000) == 500_000
    assert clamp_max_tokens("Unknown", 0) == 1


# --------------------------------------------------------- model list ---
def test_parse_live_list_drops_routing_ids(live_models_payload):
    models = parse_models(live_models_payload)
    ids = [m.id for m in models]
    for routing in ("Clef", "d3", "d3-flash"):
        assert routing not in ids
    assert ids == [
        "DeepSeek-V4.1-Flash",
        "DeepSeek-V4-Flash",
        "Qwen3.8-27B",
        "Qwen4-35B-A3B",
        "Gemma-4-31B-IT",
        "MiniCPM-V-4.7-35B-A3B",
        "MiniCPM-V-4.7-1B",
        "MiniCPM5-2B",
    ]
    vision = {m.id for m in models if m.vision}
    assert vision == {"DeepSeek-V4.1-Flash", "Qwen3.8-27B", "Qwen4-35B-A3B", "Gemma-4-31B-IT", "MiniCPM-V-4.7-35B-A3B", "MiniCPM-V-4.7-1B"}


def test_parse_unknown_model_sorted_after_known_and_flags():
    payload = {
        "data": [
            {"id": "Zeta-1", "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
             "supported_parameters": ["temperature"]},
            {"id": "Qwen3.8-27B", "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]}},
            {"id": "Alpha", "architecture": {"output_modalities": ["text"]}},
            {"id": "Router", "architecture": {"output_modalities": ["decision"]}},
            {"id": "Embed", "architecture": {"input_modalities": ["text"], "output_modalities": ["embedding"]}},
            {"id": "Qwen3.8-27B"},  # duplicate
            {"nope": 1},
            "junk",
        ]
    }
    models = parse_models(payload)
    assert [m.id for m in models] == ["Qwen3.8-27B", "Alpha", "Zeta-1"]
    by_id = {m.id: m for m in models}
    assert by_id["Zeta-1"].vision and not by_id["Zeta-1"].supports_effort
    assert by_id["Zeta-1"].max_output is None
    assert not by_id["Alpha"].vision and by_id["Alpha"].supports_effort
    assert by_id["Qwen3.8-27B"].max_output == 131_072


@pytest.mark.parametrize("bad", [None, {}, {"data": None}, {"data": "x"}, []])
def test_parse_bad_payloads(bad):
    assert parse_models(bad) == []


def test_catalog_falls_back_without_fetcher():
    cat = ModelCatalog(fetch=None)
    assert cat.chat_model_ids() == [m.id for m in catalog.STATIC_MODELS]
    assert "DeepSeek-V4-Flash" not in cat.vision_model_ids()
    assert "MiniCPM5-2B" not in cat.vision_model_ids()
    assert cat.vision_model_ids()[0] == "DeepSeek-V4.1-Flash"
    assert not cat.is_live()


def test_catalog_falls_back_when_fetch_fails():
    def boom():
        raise RuntimeError("offline")

    cat = ModelCatalog(fetch=boom)
    assert cat.refresh_now() is False
    assert cat.chat_model_ids() == [m.id for m in catalog.STATIC_MODELS]


def test_catalog_uses_live_list(live_models_payload):
    payload = dict(live_models_payload)
    payload["data"] = [m for m in payload["data"] if m["id"] != "MiniCPM5-2B"] + [
        {"id": "Brand-New-VL", "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]}}
    ]
    cat = ModelCatalog(fetch=lambda: payload)
    assert cat.refresh_now() is True
    ids = cat.chat_model_ids()
    assert "MiniCPM5-2B" not in ids and ids[-1] == "Brand-New-VL"
    assert "Brand-New-VL" in cat.vision_model_ids()
    assert cat.is_live()
    # get() falls back to static metadata for ids missing from the live list
    assert cat.get("MiniCPM5-2B").max_output == 131_072


def test_catalog_keeps_previous_list_when_refresh_returns_nothing(live_models_payload):
    responses = [live_models_payload, {"data": []}]
    cat = ModelCatalog(fetch=lambda: responses.pop(0))
    cat.refresh_now()
    cat.refresh_now()
    assert cat.is_live()


def test_catalog_ttl_triggers_background_refresh(live_models_payload):
    now = [1000.0]
    calls = []

    def fetch():
        calls.append(1)
        return live_models_payload

    cat = ModelCatalog(fetch=fetch, ttl_seconds=60, clock=lambda: now[0])
    cat.refresh_now()
    assert len(calls) == 1
    cat.chat_model_ids()  # fresh: no refresh
    assert len(calls) == 1
    now[0] += 61
    cat.chat_model_ids()  # stale: async refresh
    cat._thread.join(2)
    assert len(calls) == 2


def test_mark_checked_delays_refresh():
    calls = []
    cat = ModelCatalog(fetch=lambda: calls.append(1) or {"data": []}, ttl_seconds=60, clock=lambda: 0.0)
    cat.mark_checked()
    cat.chat_model_ids()
    assert calls == []


def test_first_dropdown_waits_briefly_for_startup_fetch(live_models_payload):
    gate = threading.Event()

    def slow_fetch():
        gate.wait(5)
        return live_models_payload

    cat = ModelCatalog(fetch=slow_fetch, first_wait_seconds=0.05)
    cat.refresh_async()
    # fetch still blocked -> waits only first_wait_seconds, then static list
    assert cat.chat_model_ids() == [m.id for m in catalog.STATIC_MODELS]
    gate.set()
    cat._thread.join(2)
    assert cat.is_live()
