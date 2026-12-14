"""Small HTTP client for the AMD Token Lab OpenAI-compatible API.

Standard library only (urllib), so the node pack adds no dependencies.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import DEFAULT_BASE_URL, KEY_PAGE_URL, LOG_PREFIX, SOURCE_TAG, USER_AGENT

log = logging.getLogger(__name__)

BASE_URL_ENV = "AMD_TOKENLAB_BASE_URL"
TIMEOUT_ENV = "AMD_TOKENLAB_TIMEOUT"
DEFAULT_TIMEOUT = 300.0
MODELS_TIMEOUT = 5.0
RETRY_STATUSES = frozenset({429, 502, 503, 504})
MAX_RETRY_AFTER = 30.0
ALLOWANCE_NOTE = (
    "AMD Token Lab is free; each key has a rate limit and a usage-point allowance "
    f"- see {KEY_PAGE_URL}."
)


# ---------------------------------------------------------------- errors ---
class TokenLabError(RuntimeError):
    """Base class; the message is meant to be shown to the ComfyUI user as is."""

    status: Optional[int] = None

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


class MissingKeyError(TokenLabError):
    pass


class AuthError(TokenLabError):
    pass


class RateLimitError(TokenLabError):
    pass


class ServiceUnavailableError(TokenLabError):
    pass


class BadRequestError(TokenLabError):
    pass


class ModelNotFoundError(TokenLabError):
    pass


class TokenLabTimeout(TokenLabError):
    pass


class NetworkError(TokenLabError):
    pass


class EmptyResponseError(TokenLabError):
    pass


# ---------------------------------------------------------------- config ---
def base_url() -> str:
    return (os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).strip().rstrip("/")


def default_timeout() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    try:
        value = float(raw) if raw else DEFAULT_TIMEOUT
    except ValueError:
        value = DEFAULT_TIMEOUT
    return max(5.0, value)


def build_headers(api_key: str, stream: bool = False, has_body: bool = True) -> Dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "text/event-stream" if stream else "application/json",
        "User-Agent": USER_AGENT,
        "X-Source": SOURCE_TAG,
    }
    if has_body:
        headers["Content-Type"] = "application/json"
    return headers


def redact(text: str, secret: Optional[str]) -> str:
    if secret and text:
        text = text.replace(secret, "***")
    return text


def _short(text: str, limit: int = 400) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def extract_error_message(body: str) -> str:
    """Best-effort human message from an error response body."""
    body = (body or "").strip()
    if not body:
        return ""
    try:
        data = json.loads(body)
    except ValueError:
        return _short(body)
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            for key in ("message", "detail", "msg", "error"):
                val = err.get(key)
                if isinstance(val, str) and val.strip():
                    return _short(val)
                if isinstance(val, (list, dict)) and val:
                    return _short(json.dumps(val))
        elif isinstance(err, str) and err.strip():
            return _short(err)
        detail = data.get("detail") or data.get("message")
        if isinstance(detail, str):
            return _short(detail)
        if detail:
            return _short(json.dumps(detail))
    return _short(body)


def error_for_status(status: int, body: str, model: Optional[str] = None) -> TokenLabError:
    """Map an HTTP error status to a friendly exception."""
    detail = extract_error_message(body)
    suffix = f" Server said: {detail}" if detail else ""
    model_txt = f" for model '{model}'" if model else ""
    if status in (401, 403):
        return AuthError(
            f"AMD Token Lab did not accept the API key (HTTP {status}). Check the key in "
            f"AMD_TOKENLAB_API_KEY or in the key file, or create a new key at {KEY_PAGE_URL}.{suffix}",
            status,
        )
    if status == 404:
        return ModelNotFoundError(
            f"AMD Token Lab could not find what was requested{model_txt} (HTTP 404). "
            "The model may have been renamed or retired: pick another model "
            "(press R in ComfyUI to refresh the node definitions)." + suffix,
            status,
        )
    if status == 413:
        return BadRequestError(
            f"The request was too large (HTTP 413){model_txt}. Try a smaller image or a shorter prompt.{suffix}",
            status,
        )
    if status == 429:
        return RateLimitError(
            f"AMD Token Lab is not accepting more requests from this key right now (HTTP 429), "
            f"even after one retry. Wait a little and queue again. {ALLOWANCE_NOTE}{suffix}",
            status,
        )
    if status in (502, 503, 504):
        return ServiceUnavailableError(
            f"AMD Token Lab{model_txt} is temporarily unavailable (HTTP {status}), even after one retry. "
            f"Please try again shortly or pick another model.{suffix}",
            status,
        )
    if 400 <= status < 500:
        return BadRequestError(
            f"AMD Token Lab rejected the request{model_txt} (HTTP {status}).{suffix}",
            status,
        )
    return TokenLabError(f"AMD Token Lab returned an error{model_txt} (HTTP {status}).{suffix}", status)


def _retry_delay(headers: Any, attempt: int) -> float:
    value = None
    try:
        value = headers.get("Retry-After") if headers is not None else None
    except Exception:
        value = None
    if value:
        try:
            return min(MAX_RETRY_AFTER, max(0.5, float(value)))
        except ValueError:
            pass
    return 2.0 * (2 ** attempt)


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, (socket.timeout, TimeoutError))


# ---------------------------------------------------------------- client ---
@dataclass
class ChatResult:
    text: str
    reasoning: str
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)


Opener = Callable[..., Any]


class TokenLabClient:
    def __init__(
        self,
        api_key: str,
        base: Optional[str] = None,
        timeout: Optional[float] = None,
        opener: Optional[Opener] = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 1,
    ):
        if not api_key:
            raise MissingKeyError("No AMD Token Lab API key was provided.")
        self._key = api_key
        self.base_url = (base or base_url()).rstrip("/")
        self.timeout = timeout if timeout is not None else default_timeout()
        self._open = opener or urllib.request.urlopen
        self._sleep = sleep
        self.max_retries = max_retries

    # -- low level ----------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        body: Optional[dict] = None,
        stream: bool = False,
        timeout: Optional[float] = None,
        model: Optional[str] = None,
        check_interrupt: Optional[Callable[[], None]] = None,
    ):
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = build_headers(self._key, stream=stream, has_body=data is not None)
        timeout = self.timeout if timeout is None else timeout
        attempt = 0
        while True:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                return self._open(req, timeout=timeout)
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    err_body = exc.read().decode("utf-8", "replace")
                except Exception:
                    err_body = ""
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass
                if status in RETRY_STATUSES and attempt < self.max_retries:
                    delay = _retry_delay(exc.headers, attempt)
                    log.warning(
                        "%s HTTP %s from AMD Token Lab%s; retrying in %.1f s.",
                        LOG_PREFIX, status, f" ({model})" if model else "", delay,
                    )
                    self._wait(delay, check_interrupt)
                    attempt += 1
                    continue
                raise error_for_status(status, redact(err_body, self._key), model) from None
            except Exception as exc:  # URLError, socket errors, TLS errors
                if _is_timeout(exc):
                    raise TokenLabTimeout(
                        f"No response from AMD Token Lab within {timeout:.0f} s"
                        f"{f' (model {model})' if model else ''}. Try again, lower max_tokens or the "
                        f"reasoning effort, or set {TIMEOUT_ENV} to allow more seconds."
                    ) from None
                reason = getattr(exc, "reason", exc)
                raise NetworkError(
                    f"Could not connect to AMD Token Lab at {self.base_url}: {redact(str(reason), self._key)}. "
                    "Check the internet connection and proxy settings (HTTPS_PROXY)."
                ) from None

    def _wait(self, seconds: float, check_interrupt: Optional[Callable[[], None]]) -> None:
        remaining = float(seconds)
        while remaining > 0:
            if check_interrupt is not None:
                check_interrupt()
            step = min(0.25, remaining)
            self._sleep(step)
            remaining -= step

    # -- endpoints ----------------------------------------------------------
    def list_models(self, timeout: float = MODELS_TIMEOUT) -> dict:
        resp = self._request("GET", "/models", timeout=timeout)
        try:
            raw = resp.read()
        except Exception as exc:
            if _is_timeout(exc):
                raise TokenLabTimeout(f"Timed out reading the model list after {timeout:.0f} s.") from None
            raise NetworkError(f"Could not read the model list: {exc}") from None
        finally:
            _close(resp)
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            raise TokenLabError("AMD Token Lab returned an unreadable model list.") from None

    def chat(
        self,
        payload: dict,
        check_interrupt: Optional[Callable[[], None]] = None,
    ) -> ChatResult:
        """POST /chat/completions. Streams when payload['stream'] is true."""
        model = payload.get("model")
        stream = bool(payload.get("stream"))
        resp = self._request(
            "POST", "/chat/completions", body=payload, stream=stream, model=model,
            check_interrupt=check_interrupt,
        )
        try:
            ctype = ""
            try:
                ctype = (resp.headers.get("Content-Type") or "").lower()
            except Exception:
                ctype = ""
            if stream and "json" not in ctype:
                result = _read_stream(resp, check_interrupt, model, self.timeout)
            else:
                result = _read_json_completion(resp, model, self.timeout)
        finally:
            _close(resp)
        return finalize_result(result)


def _close(resp: Any) -> None:
    try:
        resp.close()
    except Exception:
        pass


def _stream_error(chunk: dict, model: Optional[str]) -> Optional[TokenLabError]:
    err = chunk.get("error")
    if not err:
        return None
    status = None
    if isinstance(err, dict):
        code = err.get("code") or err.get("status")
        if isinstance(code, int):
            status = code
        elif isinstance(code, str) and code.isdigit():
            status = int(code)
    body = json.dumps({"error": err})
    if status:
        return error_for_status(status, body, model)
    return TokenLabError(f"AMD Token Lab reported an error while generating: {extract_error_message(body)}")


class _Passthrough(Exception):
    """Carries an exception raised by the interrupt callback out of the read loop."""

    def __init__(self, exc: BaseException):
        super().__init__(str(exc))
        self.exc = exc


def _read_stream(resp: Any, check_interrupt, model: Optional[str], timeout: float) -> ChatResult:
    text: List[str] = []
    reasoning: List[str] = []
    finish_reason = None
    model_name = model
    usage: Dict[str, Any] = {}
    try:
        for raw in resp:
            if check_interrupt is not None:
                try:
                    check_interrupt()
                except BaseException as exc:  # e.g. ComfyUI's InterruptProcessingException
                    raise _Passthrough(exc) from None
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else str(raw).strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if not isinstance(chunk, dict):
                continue
            err = _stream_error(chunk, model)
            if err is not None:
                raise err
            model_name = chunk.get("model") or model_name
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or choice.get("message") or {}
                piece = delta.get("content")
                if isinstance(piece, str):
                    text.append(piece)
                think = delta.get("reasoning_content")
                if not isinstance(think, str) or not think:
                    think = delta.get("reasoning")
                if isinstance(think, str):
                    reasoning.append(think)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    except _Passthrough as wrapped:
        raise wrapped.exc from None
    except TokenLabError:
        raise
    except Exception as exc:
        if _is_timeout(exc):
            raise TokenLabTimeout(
                f"AMD Token Lab stopped sending data for {timeout:.0f} s"
                f"{f' (model {model})' if model else ''}. Try again or set {TIMEOUT_ENV} higher."
            ) from None
        raise NetworkError(f"The connection to AMD Token Lab broke while reading the answer: {exc}") from None
    return ChatResult("".join(text), "".join(reasoning), finish_reason, model_name, usage)


def _read_json_completion(resp: Any, model: Optional[str], timeout: float) -> ChatResult:
    try:
        raw = resp.read()
    except Exception as exc:
        if _is_timeout(exc):
            raise TokenLabTimeout(f"Timed out waiting for AMD Token Lab after {timeout:.0f} s.") from None
        raise NetworkError(f"Could not read the answer from AMD Token Lab: {exc}") from None
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise TokenLabError("AMD Token Lab returned a response that is not valid JSON.") from None
    err = _stream_error(data, model) if isinstance(data, dict) else None
    if err is not None:
        raise err
    choices = (data.get("choices") or []) if isinstance(data, dict) else []
    if not choices:
        raise EmptyResponseError("AMD Token Lab returned no choices.")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):  # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    think = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return ChatResult(
        content or "",
        think if isinstance(think, str) else "",
        choice.get("finish_reason"),
        data.get("model") or model,
        data.get("usage") or {},
    )


def split_inline_reasoning(text: str) -> Tuple[str, str]:
    """Split '<think>...</think>answer' style output into (answer, reasoning)."""
    if "</think>" not in text:
        return text, ""
    before, after = text.split("</think>", 1)
    reasoning = before.replace("<think>", "", 1).strip()
    return after.strip(), reasoning


def finalize_result(result: ChatResult) -> ChatResult:
    text, reasoning = result.text, result.reasoning
    if not reasoning.strip() and "</think>" in text:
        text, reasoning = split_inline_reasoning(text)
    result.text = text.strip()
    result.reasoning = reasoning.strip()
    return result


# ------------------------------------------------------------- payloads ---
def text_message(role: str, text: str) -> dict:
    return {"role": role, "content": text}


def image_message(text: str, data_urls: Iterable[str]) -> dict:
    parts: List[dict] = [{"type": "text", "text": text}]
    for url in data_urls:
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": parts}


def build_chat_payload(
    model: str,
    messages: List[dict],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
    stream: bool = True,
) -> dict:
    """Assemble a /chat/completions body. ``reasoning_effort`` must already be resolved."""
    payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    if temperature is not None:
        payload["temperature"] = round(float(temperature), 4)
    if seed is not None:
        payload["seed"] = int(seed)
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload
