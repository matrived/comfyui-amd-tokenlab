"""End-to-end check against a running ComfyUI with this pack installed.

Start ComfyUI first (with AMD_TOKENLAB_API_KEY set in its environment), e.g.

    python main.py --cpu --listen 127.0.0.1 --port 8199

then run

    python scripts/e2e_comfyui.py --url http://127.0.0.1:8199

The script only talks to the local ComfyUI server; ComfyUI makes the
Token Lab calls. It runs four small workflows, one at a time, with a pause in
between so it stays well inside a key's request allowance.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

NODES = ["AMDTokenLabChat", "AMDTokenLabPromptWriter", "AMDTokenLabImageCaption"]
EXPECTED_TEMPLATES = {"tokenlab-prompt-writer-to-image", "tokenlab-caption-an-image"}


def http(url: str, data: dict | None = None, timeout: float = 30.0):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"} if body else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        ctype = resp.headers.get("Content-Type", "")
        return resp.status, (json.loads(raw) if "json" in ctype else raw.decode("utf-8", "replace"))


def check(cond: bool, msg: str, failures: list) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def run_prompt(base: str, prompt: dict, label: str, timeout: float = 600.0) -> dict:
    client_id = str(uuid.uuid4())
    try:
        _, res = http(f"{base}/prompt", {"prompt": prompt, "client_id": client_id})
    except urllib.error.HTTPError as exc:
        return {"error": f"/prompt rejected: HTTP {exc.code} {exc.read().decode('utf-8', 'replace')}"}
    pid = res["prompt_id"]
    started = time.time()
    while time.time() - started < timeout:
        _, hist = http(f"{base}/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("completed") or status.get("status_str") in ("success", "error"):
                entry["_seconds"] = round(time.time() - started, 1)
                return entry
        time.sleep(1.0)
    return {"error": f"{label}: timed out after {timeout} s"}


def preview_text(entry: dict, node_id: str) -> str:
    out = entry.get("outputs", {}).get(node_id, {})
    text = out.get("text")
    if isinstance(text, list):
        return "".join(str(t) for t in text)
    return text or ""


def error_text(entry: dict) -> str:
    if "error" in entry:
        return entry["error"]
    for kind, data in entry.get("status", {}).get("messages", []):
        if kind == "execution_error":
            return f"{data.get('node_type')}: {data.get('exception_message')}"
    return ""


def workflows() -> list:
    preview = lambda src: {"class_type": "PreviewAny", "inputs": {"source": [src, 0]}}  # noqa: E731
    return [
        (
            "Chat - DeepSeek-V4.1-Flash",
            {
                "1": {"class_type": "AMDTokenLabChat", "inputs": {
                    "prompt": "In one short sentence, what is ComfyUI?", "model": "DeepSeek-V4.1-Flash",
                    "reasoning_effort": "auto", "max_tokens": 1024, "temperature": 0.7, "seed": 11,
                    "system_prompt": "You are concise."}},
                "2": preview("1"),
                "3": {"class_type": "PreviewAny", "inputs": {"source": ["1", 1]}},
            },
            {"text": "2", "reasoning": "3"},
        ),
        (
            "Prompt Writer - DeepSeek-V4.1-Flash",
            {
                "1": {"class_type": "AMDTokenLabPromptWriter", "inputs": {
                    "idea": "a red fox reading a book under a street lamp in the snow",
                    "model": "DeepSeek-V4.1-Flash", "prompt_format": "natural language (Flux, SD3)",
                    "style": "watercolor", "reasoning_effort": "auto", "max_tokens": 2048, "temperature": 0.9,
                    "seed": 1234, "extra_instructions": ""}},
                "2": preview("1"),
            },
            {"prompt": "2"},
        ),
        (
            "Chat - Qwen3.8-27B at reasoning effort 'high' (sent as 'medium')",
            {
                "1": {"class_type": "AMDTokenLabChat", "inputs": {
                    "prompt": "What is 17 * 23? Reply with just the number.", "model": "Qwen3.8-27B",
                    "reasoning_effort": "high", "max_tokens": 4096, "temperature": 0.6, "seed": 5}},
                "2": preview("1"),
                "3": {"class_type": "PreviewAny", "inputs": {"source": ["1", 1]}},
            },
            {"text": "2", "reasoning": "3"},
        ),
        (
            "Image Caption - EmptyImage (solid red) with MiniCPM-V-4.7-35B-A3B",
            {
                "1": {"class_type": "EmptyImage", "inputs": {"width": 256, "height": 192, "batch_size": 1,
                                                              "color": 0xFF0000}},
                "2": {"class_type": "AMDTokenLabImageCaption", "inputs": {
                    "image": ["1", 0], "model": "MiniCPM-V-4.7-35B-A3B", "preset": "short caption",
                    "instruction": "Describe this image in detail.", "batch": "first image",
                    "reasoning_effort": "auto", "max_tokens": 1024, "temperature": 0.3, "seed": 1}},
                "3": preview("2"),
            },
            {"caption": "3"},
        ),
        (
            "Image Caption - LoadImage example.png with Gemma-4-31B-IT",
            {
                "1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
                "2": {"class_type": "AMDTokenLabImageCaption", "inputs": {
                    "image": ["1", 0], "model": "Gemma-4-31B-IT", "preset": "use instruction",
                    "instruction": "Describe this image in detail.", "batch": "first image",
                    "reasoning_effort": "auto", "max_tokens": 1024, "temperature": 0.3, "seed": 1}},
                "3": preview("2"),
            },
            {"caption": "3"},
        ),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    ap.add_argument("--pack-dir", default="comfyui-amd-tokenlab", help="folder name under custom_nodes")
    ap.add_argument("--pause", type=float, default=15.0, help="seconds between workflows")
    ap.add_argument("--skip-runs", action="store_true", help="only check registration, docs and templates")
    args = ap.parse_args()
    base = args.url.rstrip("/")
    failures: list = []

    print("== Node registration (/object_info)")
    for node in NODES:
        _, info = http(f"{base}/object_info/{node}")
        ok = node in info
        check(ok, f"{node} registered", failures)
        if ok:
            spec = info[node]
            models = spec["input"]["required"]["model"][0]
            print(f"     display_name={spec['display_name']!r} category={spec['category']!r} "
                  f"python_module={spec.get('python_module')!r}")
            print(f"     outputs={spec['output_name']} models={models}")
            input_names = [n for section in spec["input"].values() for n in section]
            check(not any("key" in n.lower() for n in input_names), f"{node} has no API key input/widget", failures)
            check(not any(m in models for m in ("Clef", "d3", "d3-flash")), f"{node} hides routing ids", failures)

    print("== Help pages (/extensions/<pack>/docs/<Node>.md)")
    for node in NODES:
        url = f"{base}/extensions/{urllib.parse.quote(args.pack_dir)}/docs/{node}.md"
        try:
            status, body = http(url)
        except urllib.error.HTTPError as exc:
            status, body = exc.code, ""
        check(status == 200 and body.startswith("# Token Lab"), f"GET {url} -> {status}", failures)

    print("== Workflow templates (/api/workflow_templates)")
    _, templates = http(f"{base}/api/workflow_templates")
    names = set(templates.get(args.pack_dir, []))
    print(f"     listed: {sorted(names)}")
    check(EXPECTED_TEMPLATES <= names, "both example workflows listed", failures)
    for name in sorted(EXPECTED_TEMPLATES):
        for ext in ("json", "jpg"):
            url = f"{base}/api/workflow_templates/{urllib.parse.quote(args.pack_dir)}/{name}.{ext}"
            try:
                req = urllib.request.urlopen(url, timeout=30)
                status = req.status
                req.close()
            except urllib.error.HTTPError as exc:
                status = exc.code
            check(status == 200, f"GET {url} -> {status}", failures)

    if args.skip_runs:
        return 1 if failures else 0

    print("== Workflows through /prompt")
    for i, (label, prompt, outputs) in enumerate(workflows()):
        if i:
            time.sleep(args.pause)
        print(f"-- {label}")
        entry = run_prompt(base, prompt, label)
        err = error_text(entry)
        status = entry.get("status", {}).get("status_str")
        check(not err and status == "success", f"status={status} in {entry.get('_seconds')} s {err}", failures)
        for name, node_id in outputs.items():
            text = preview_text(entry, node_id)
            shown = text if len(text) <= 1200 else text[:1200] + " ...[truncated]"
            print(f"     {name} ({len(text)} chars): {shown}")
            if name != "reasoning":
                check(bool(text.strip()), f"{name} is not empty", failures)

    print("== Result:", "ALL PASSED" if not failures else f"{len(failures)} FAILED")
    for f in failures:
        print("   -", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
