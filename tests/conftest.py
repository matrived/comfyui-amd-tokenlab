import email.message
import io
import json
import os
import sys
import types
import urllib.error

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FAKE_KEY = "tl-test-key-0123456789"


@pytest.fixture(autouse=True)
def comfy_user_dir(monkeypatch, tmp_path):
    """No real key, no real network; a fake ComfyUI `folder_paths` with an empty user directory."""
    for var in ("AMD_TOKENLAB_API_KEY", "AMD_TOKENLAB_BASE_URL", "AMD_TOKENLAB_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)

    def _blocked(*args, **kwargs):
        raise AssertionError("unit tests must not open real network connections")

    monkeypatch.setattr("urllib.request.urlopen", _blocked)

    user_dir = tmp_path / "comfy_user"
    user_dir.mkdir()
    fake = types.ModuleType("folder_paths")
    fake.get_user_directory = lambda: str(user_dir)
    monkeypatch.setitem(sys.modules, "folder_paths", fake)
    yield user_dir


class FakeResponse:
    def __init__(self, body=b"", lines=None, content_type="application/json", status=200):
        self._body = body if isinstance(body, bytes) else body.encode("utf-8")
        self._lines = lines
        msg = email.message.Message()
        msg["Content-Type"] = content_type
        self.headers = msg
        self.status = status
        self.closed = False

    def read(self):
        return self._body

    def __iter__(self):
        if self._lines is None:
            return iter(self._body.splitlines(keepends=True))
        return iter(self._lines)

    def close(self):
        self.closed = True


def sse(*chunks, done=True):
    lines = []
    for chunk in chunks:
        payload = chunk if isinstance(chunk, str) else json.dumps(chunk)
        lines.append(f"data: {payload}\n".encode())
        lines.append(b"\n")
    if done:
        lines.append(b"data: [DONE]\n")
    return FakeResponse(lines=lines, content_type="text/event-stream")


def delta(content=None, reasoning_content=None, reasoning=None, finish_reason=None, model="M"):
    d = {}
    if content is not None:
        d["content"] = content
    if reasoning_content is not None:
        d["reasoning_content"] = reasoning_content
    if reasoning is not None:
        d["reasoning"] = reasoning
    return {"model": model, "choices": [{"index": 0, "delta": d, "finish_reason": finish_reason}]}


def http_error(code, body="", retry_after=None, url="https://x/v1/chat/completions"):
    hdrs = email.message.Message()
    if retry_after is not None:
        hdrs["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError(url, code, "err", hdrs, io.BytesIO(body.encode("utf-8")))


class FakeOpener:
    """Stands in for urllib.request.urlopen. Each queued item is a response or an exception."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, req, timeout=None):
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        self.requests.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": body,
                "timeout": timeout,
            }
        )
        if not self.outcomes:
            raise AssertionError("unexpected extra request")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
def live_models_payload():
    with open(os.path.join(os.path.dirname(__file__), "data", "models_response.json"), encoding="utf-8") as fh:
        return json.load(fh)
