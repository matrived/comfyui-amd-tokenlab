import json
import socket
import urllib.error

import pytest

from amd_tokenlab import USER_AGENT, __version__, api
from conftest import FAKE_KEY, FakeOpener, FakeResponse, delta, http_error, sse


def client(opener, **kw):
    sleeps = []
    c = api.TokenLabClient(FAKE_KEY, opener=opener, sleep=sleeps.append, **kw)
    c.sleeps = sleeps
    return c


def payload(**kw):
    return api.build_chat_payload("DeepSeek-V4.1-Flash", [api.text_message("user", "hi")], **kw)


# ------------------------------------------------------------ headers ---
def test_headers_include_source_and_user_agent():
    h = api.build_headers("k", stream=True)
    assert h["X-Source"] == "comfyui"
    assert h["User-Agent"] == f"comfyui-amd-tokenlab/{__version__}" == USER_AGENT
    assert h["Authorization"] == "Bearer k"
    assert h["Accept"] == "text/event-stream"
    assert h["Content-Type"] == "application/json"
    assert "Content-Type" not in api.build_headers("k", has_body=False)


def test_x_source_value_matches_gateway_charset():
    import re

    assert re.fullmatch(r"[a-zA-Z0-9./-]+", api.SOURCE_TAG)


def test_chat_request_url_headers_and_body():
    opener = FakeOpener(sse(delta(content="Hel"), delta(content="lo", finish_reason="stop")))
    c = client(opener)
    res = c.chat(payload(max_tokens=64, temperature=0.7, seed=5, reasoning_effort="low"))
    assert res.text == "Hello"
    req = opener.requests[0]
    assert req["url"] == "https://api.tokenlab.amd.com/v1/chat/completions"
    assert req["method"] == "POST"
    assert req["headers"]["x-source"] == "comfyui"
    assert req["headers"]["user-agent"] == USER_AGENT
    assert req["headers"]["authorization"] == f"Bearer {FAKE_KEY}"
    assert req["body"] == {
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "max_tokens": 64,
        "temperature": 0.7,
        "seed": 5,
        "reasoning_effort": "low",
    }


def test_payload_omits_unset_fields():
    body = payload()
    assert set(body) == {"model", "messages", "stream"}


def test_default_endpoint_and_headers():
    opener = FakeOpener(FakeResponse(json.dumps({"data": []})))
    api.TokenLabClient(FAKE_KEY, opener=opener).list_models()
    assert opener.requests[0]["url"] == "https://api.tokenlab.amd.com/v1/models"
    assert opener.requests[0]["method"] == "GET"
    assert opener.requests[0]["headers"]["x-source"] == "comfyui"


def test_base_and_timeout_arguments():
    opener = FakeOpener(FakeResponse(json.dumps({"data": []})))
    c = api.TokenLabClient(FAKE_KEY, base="http://127.0.0.1:9999/v1/", timeout=42, opener=opener)
    assert c.timeout == 42
    c.list_models()
    assert opener.requests[0]["url"] == "http://127.0.0.1:9999/v1/models"
    assert api.TokenLabClient(FAKE_KEY, opener=opener).timeout == api.DEFAULT_TIMEOUT


def test_list_models_uses_short_timeout():
    opener = FakeOpener(FakeResponse(json.dumps({"data": [{"id": "x"}]})))
    data = client(opener).list_models()
    assert data["data"][0]["id"] == "x"
    assert opener.requests[0]["timeout"] == api.MODELS_TIMEOUT


# ---------------------------------------------------------- streaming ---
def test_stream_collects_reasoning_content_and_reasoning():
    opener = FakeOpener(
        sse(
            ": keep-alive",
            delta(reasoning_content="think "),
            delta(reasoning="more"),
            delta(content="answer", finish_reason="stop"),
        )
    )
    res = client(opener).chat(payload())
    assert res.text == "answer"
    assert res.reasoning == "think more"
    assert res.finish_reason == "stop"


def test_stream_ignores_malformed_lines_and_stops_at_done():
    resp = FakeResponse(
        lines=[b"event: ping\n", b"data: {not json\n", b"data: " + json.dumps(delta(content="ok")).encode() + b"\n",
               b"data: [DONE]\n", b"data: " + json.dumps(delta(content="IGNORED")).encode() + b"\n"],
        content_type="text/event-stream",
    )
    res = client(FakeOpener(resp)).chat(payload())
    assert res.text == "ok"


def test_inline_think_tags_are_split():
    res = client(FakeOpener(sse(delta(content="<think>plan</think>\n\nfinal")))).chat(payload())
    assert res.text == "final"
    assert res.reasoning == "plan"


def test_split_inline_reasoning_without_open_tag():
    assert api.split_inline_reasoning("plan</think>done") == ("done", "plan")
    assert api.split_inline_reasoning("plain") == ("plain", "")


def test_stream_error_chunk_is_mapped():
    opener = FakeOpener(sse({"error": {"message": "slow down", "code": 429}}))
    with pytest.raises(api.RateLimitError):
        client(opener).chat(payload())


def test_json_response_when_server_does_not_stream():
    body = {"model": "M", "choices": [{"message": {"content": "hi", "reasoning": "r"}, "finish_reason": "stop"}]}
    res = client(FakeOpener(FakeResponse(json.dumps(body)))).chat(payload())
    assert (res.text, res.reasoning, res.finish_reason) == ("hi", "r", "stop")


def test_non_stream_reasoning_content_preferred():
    body = {"choices": [{"message": {"content": "a", "reasoning_content": "rc", "reasoning": "r"}}]}
    res = client(FakeOpener(FakeResponse(json.dumps(body)))).chat(payload(stream=False))
    assert res.reasoning == "rc"


def test_interrupt_callback_propagates_unchanged():
    class Interrupted(Exception):
        pass

    def check():
        raise Interrupted()

    with pytest.raises(Interrupted):
        client(FakeOpener(sse(delta(content="x")))).chat(payload(), check_interrupt=check)


# ------------------------------------------------------- error mapping ---
@pytest.mark.parametrize(
    "status,exc",
    [
        (400, api.BadRequestError),
        (401, api.AuthError),
        (403, api.AuthError),
        (404, api.ModelNotFoundError),
        (413, api.BadRequestError),
        (422, api.BadRequestError),
        (500, api.TokenLabError),
    ],
)
def test_error_mapping_without_retry(status, exc):
    opener = FakeOpener(http_error(status, json.dumps({"error": {"message": "boom"}})))
    c = client(opener)
    with pytest.raises(exc) as info:
        c.chat(payload())
    assert "boom" in str(info.value)
    assert info.value.status == status
    assert len(opener.requests) == 1
    assert c.sleeps == []


def test_401_message_points_to_key_page():
    with pytest.raises(api.AuthError) as info:
        client(FakeOpener(http_error(401, '{"detail":"Invalid API key"}'))).chat(payload())
    msg = str(info.value)
    assert "notebooks.amd.com/tokenlab" in msg and "AMD_TOKENLAB_API_KEY" in msg
    assert "Invalid API key" in msg


def test_400_effort_message_is_surfaced():
    body = json.dumps({"error": {"message": "reasoning_effort 'high' is not supported", "type": "invalid_request"}})
    with pytest.raises(api.BadRequestError) as info:
        client(FakeOpener(http_error(400, body))).chat(payload())
    assert "reasoning_effort 'high' is not supported" in str(info.value)


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_retry_once_then_success(status):
    opener = FakeOpener(http_error(status, "busy", retry_after=3), sse(delta(content="ok")))
    c = client(opener)
    assert c.chat(payload()).text == "ok"
    assert len(opener.requests) == 2
    assert sum(c.sleeps) == pytest.approx(3.0)


def test_retry_backoff_without_retry_after():
    opener = FakeOpener(http_error(503, ""), sse(delta(content="ok")))
    c = client(opener)
    c.chat(payload())
    assert sum(c.sleeps) == pytest.approx(2.0)


def test_retry_after_is_capped():
    opener = FakeOpener(http_error(429, "", retry_after=3600), sse(delta(content="ok")))
    c = client(opener)
    c.chat(payload())
    assert sum(c.sleeps) == pytest.approx(api.MAX_RETRY_AFTER)


def test_429_twice_gives_friendly_rate_limit_error():
    opener = FakeOpener(http_error(429, "x"), http_error(429, '{"error":"too many requests"}'))
    with pytest.raises(api.RateLimitError) as info:
        client(opener).chat(payload())
    msg = str(info.value)
    assert "rate limit and a usage-point allowance" in msg
    assert "https://notebooks.amd.com/tokenlab" in msg
    assert len(opener.requests) == 2


def test_503_twice_gives_unavailable_error():
    opener = FakeOpener(http_error(503, ""), http_error(503, ""))
    with pytest.raises(api.ServiceUnavailableError):
        client(opener).chat(payload())


def test_timeout_on_connect():
    opener = FakeOpener(urllib.error.URLError(socket.timeout("timed out")))
    with pytest.raises(api.TokenLabTimeout) as info:
        client(opener, timeout=12).chat(payload())
    assert "12 s" in str(info.value)


def test_timeout_while_streaming():
    class SlowResponse(FakeResponse):
        def __iter__(self):
            yield b"data: " + json.dumps(delta(content="a")).encode() + b"\n"
            raise socket.timeout("read timed out")

    with pytest.raises(api.TokenLabTimeout):
        client(FakeOpener(SlowResponse(content_type="text/event-stream"))).chat(payload())


def test_network_error():
    opener = FakeOpener(urllib.error.URLError(OSError("Name or service not known")))
    with pytest.raises(api.NetworkError) as info:
        client(opener).chat(payload())
    assert "Name or service not known" in str(info.value)


def test_key_never_appears_in_error_messages():
    body = json.dumps({"error": {"message": f"bad key {FAKE_KEY}"}})
    with pytest.raises(api.AuthError) as info:
        client(FakeOpener(http_error(401, body))).chat(payload())
    assert FAKE_KEY not in str(info.value)
    assert "***" in str(info.value)


def test_missing_key_rejected():
    with pytest.raises(api.MissingKeyError):
        api.TokenLabClient("")


def test_extract_error_message_variants():
    assert api.extract_error_message('{"error": {"message": "m"}}') == "m"
    assert api.extract_error_message('{"error": "e"}') == "e"
    assert api.extract_error_message('{"detail": "d"}') == "d"
    assert api.extract_error_message("plain text") == "plain text"
    assert api.extract_error_message("") == ""


def test_image_message_shape():
    msg = api.image_message("Describe", ["data:image/png;base64,AAA"])
    assert msg == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
        ],
    }
