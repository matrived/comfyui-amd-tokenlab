"""Packaging, registry metadata and repository hygiene checks."""

import importlib.util
import json
import os
import re
import sys

import pytest

from amd_tokenlab import __version__, nodes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = pytest.importorskip("tomli")


@pytest.fixture(scope="module")
def pyproject():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)


def test_registry_metadata(pyproject):
    project = pyproject["project"]
    assert project["name"] == "comfyui-amd-tokenlab"
    assert re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]*", project["name"]) and len(project["name"]) < 100
    assert re.fullmatch(r"\d+\.\d+\.\d+", project["version"])
    assert project["version"] == __version__
    assert project["license"] == {"file": "LICENSE"}
    assert project["dependencies"] == []
    assert project["description"].startswith("Get a free API key at https://notebooks.amd.com/tokenlab.")
    assert project["urls"]["Repository"] == "https://github.com/matrived/comfyui-amd-tokenlab"
    comfy = pyproject["tool"]["comfy"]
    assert comfy["PublisherId"] == "matrived"
    assert comfy["DisplayName"].startswith("AMD Token Lab (")
    assert comfy["Icon"] == "https://raw.githubusercontent.com/matrived/comfyui-amd-tokenlab/main/assets/icon.png"
    assert comfy["Banner"] == "https://raw.githubusercontent.com/matrived/comfyui-amd-tokenlab/main/assets/banner.png"


def test_icon_is_square_and_within_registry_limits():
    from PIL import Image

    with Image.open(os.path.join(ROOT, "assets", "icon.png")) as img:
        assert img.width == img.height <= 400


def test_banner_is_21_by_9():
    from PIL import Image

    with Image.open(os.path.join(ROOT, "assets", "banner.png")) as img:
        assert img.width * 9 == img.height * 21


def test_license_holder():
    with open(os.path.join(ROOT, "LICENSE"), encoding="utf-8") as fh:
        text = fh.read()
    assert text.startswith("MIT License") and "Maharshi Trivedi" in text


def test_pack_loads_like_comfyui_loads_it(monkeypatch):
    """ComfyUI imports the folder as a package from its __init__.py."""
    name = "custom_nodes_comfyui_amd_tokenlab_test"
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    assert set(module.NODE_CLASS_MAPPINGS) == set(nodes.NODE_CLASS_MAPPINGS)
    assert module.NODE_DISPLAY_NAME_MAPPINGS == nodes.NODE_DISPLAY_NAME_MAPPINGS
    assert module.WEB_DIRECTORY == "./web"


def test_help_page_for_every_node():
    for node_id in nodes.NODE_CLASS_MAPPINGS:
        path = os.path.join(ROOT, "web", "docs", f"{node_id}.md")
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        assert text.startswith(f"# {nodes.NODE_DISPLAY_NAME_MAPPINGS[node_id]}")
        assert "AMD_TOKENLAB_API_KEY" in text and "https://notebooks.amd.com/tokenlab" in text


def test_example_workflows_have_thumbnails_and_known_nodes():
    folder = os.path.join(ROOT, "example_workflows")
    workflows = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
    assert workflows
    core = {"LoadImage", "PreviewAny", "SaveImage", "CLIPLoader", "VAELoader", "VAEDecode", "UNETLoader",
            "CLIPTextEncode", "EmptySD3LatentImage", "ModelSamplingAuraFlow", "KSampler"}
    for name in workflows:
        base = name[:-5]
        assert os.path.exists(os.path.join(folder, base + ".jpg")), f"missing thumbnail for {name}"
        with open(os.path.join(folder, name), encoding="utf-8") as fh:
            wf = json.load(fh)
        types = {n["type"] for n in wf["nodes"]}
        assert types & set(nodes.NODE_CLASS_MAPPINGS)
        assert types <= core | set(nodes.NODE_CLASS_MAPPINGS)
        node_ids = {n["id"] for n in wf["nodes"]}
        for link in wf["links"]:
            assert link[1] in node_ids and link[3] in node_ids
        for node in wf["nodes"]:
            if node["type"] in nodes.NODE_CLASS_MAPPINGS:
                assert node["properties"].get("cnr_id") == "comfyui-amd-tokenlab"


def _repo_files():
    skip_dirs = {".git", "__pycache__", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for f in filenames:
            yield os.path.join(dirpath, f)


def test_no_eval_exec_or_runtime_installs():
    pattern = re.compile(r"\b(eval|exec)\s*\(|subprocess|os\.system|pip install|importlib\.import_module\(")
    for path in _repo_files():
        if path.endswith(".py") and "/tests/" not in path:
            with open(path, encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    assert not pattern.search(line), f"{path}:{i}: {line.strip()}"


def test_no_key_like_strings_committed():
    key_like = re.compile(r"(?i)\b(sk|tl)-[a-z0-9]{24,}")
    for path in _repo_files():
        if path.endswith((".png", ".jpg")):
            continue
        with open(path, encoding="utf-8", errors="ignore") as fh:
            assert not key_like.search(fh.read()), f"key-like string in {path}"
