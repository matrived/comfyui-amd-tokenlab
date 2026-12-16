
import pytest

from amd_tokenlab import api, catalog, nodes
from conftest import FAKE_KEY, FakeOpener, delta, sse

torch = pytest.importorskip("torch")


@pytest.fixture
def opener(monkeypatch):
    """Route the nodes' HTTP calls to a FakeOpener and provide a key via env."""
    fake = FakeOpener()
    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", FAKE_KEY)
    original = api.TokenLabClient.__init__

    def patched(self, api_key, base=None, timeout=None, opener=None, sleep=None, max_retries=1):
        original(self, api_key, base=base, timeout=timeout, opener=fake, sleep=lambda s: None, max_retries=max_retries)

    monkeypatch.setattr(api.TokenLabClient, "__init__", patched)
    monkeypatch.setattr(nodes, "CATALOG", catalog.ModelCatalog(fetch=None))
    return fake


# ----------------------------------------------------------- schemas ---
def test_mappings_and_display_names():
    assert set(nodes.NODE_CLASS_MAPPINGS) == {"AMDTokenLabChat", "AMDTokenLabPromptWriter", "AMDTokenLabImageCaption"}
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS == {
        "AMDTokenLabChat": "Token Lab Chat",
        "AMDTokenLabPromptWriter": "Token Lab Prompt Writer",
        "AMDTokenLabImageCaption": "Token Lab Image Caption",
    }
    for cls in nodes.NODE_CLASS_MAPPINGS.values():
        assert cls.CATEGORY == "AMD Token Lab"
        assert hasattr(cls, cls.FUNCTION)
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)


def test_chat_inputs(monkeypatch):
    monkeypatch.setattr(nodes, "CATALOG", catalog.ModelCatalog(fetch=None))
    spec = nodes.TokenLabChat.INPUT_TYPES()
    req = spec["required"]
    assert list(req) == ["prompt", "model", "reasoning_effort", "max_tokens", "temperature", "seed"]
    assert req["prompt"][0] == "STRING" and req["prompt"][1]["multiline"]
    assert req["model"][0][0] == "DeepSeek-V4.1-Flash"
    assert req["reasoning_effort"][0] == ["auto", "none", "low", "medium", "high", "max"]
    assert req["reasoning_effort"][1]["default"] == "auto"
    assert req["seed"][1]["control_after_generate"] is True
    assert req["max_tokens"][1]["max"] == 384_000
    assert "system_prompt" in spec["optional"]
    assert nodes.TokenLabChat.RETURN_NAMES == ("text", "reasoning")
    # no widget or socket for the API key, on any node
    for cls in nodes.NODE_CLASS_MAPPINGS.values():
        names = [n for section in cls.INPUT_TYPES().values() for n in section]
        assert not any("key" in n.lower() for n in names)


def test_caption_dropdown_only_lists_vision_models(monkeypatch):
    monkeypatch.setattr(nodes, "CATALOG", catalog.ModelCatalog(fetch=None))
    models = nodes.TokenLabImageCaption.INPUT_TYPES()["required"]["model"][0]
    assert "DeepSeek-V4-Flash" not in models and "MiniCPM5-2B" not in models
    assert "Qwen3.8-27B" in models and "MiniCPM-V-4.7-1B" in models


def test_dropdowns_follow_live_list(monkeypatch, live_models_payload):
    cat = catalog.ModelCatalog(fetch=lambda: live_models_payload)
    cat.refresh_now()
    monkeypatch.setattr(nodes, "CATALOG", cat)
    models = nodes.TokenLabChat.INPUT_TYPES()["required"]["model"][0]
    assert "Clef" not in models and "d3" not in models and "d3-flash" not in models
    assert len(models) == 8 and "Qwen4-35B-A3B" in models


def test_validate_inputs_accepts_models_outside_the_list():
    for cls in nodes.NODE_CLASS_MAPPINGS.values():
        assert cls.VALIDATE_INPUTS(model="Some-Future-Model") is True
        assert cls.VALIDATE_INPUTS() is True
        assert isinstance(cls.VALIDATE_INPUTS(model=""), str)


# --------------------------------------------------------- execution ---
def test_chat_runs_and_returns_text_and_reasoning(opener):
    opener.outcomes.append(sse(delta(reasoning_content="hmm"), delta(content="Hi!", finish_reason="stop")))
    text, reasoning = nodes.TokenLabChat().run(
        prompt="Say hi", model="DeepSeek-V4.1-Flash", reasoning_effort="auto", max_tokens=100,
        temperature=0.5, seed=7, system_prompt="Be brief.",
    )
    assert (text, reasoning) == ("Hi!", "hmm")
    req = opener.requests[0]
    assert req["headers"]["x-source"] == "comfyui"
    body = req["body"]
    assert body["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi"}]
    assert "reasoning_effort" not in body  # auto
    assert body["seed"] == 7 and body["max_tokens"] == 100 and body["temperature"] == 0.5


def test_chat_qwen_high_is_clamped_and_tokens_capped(opener):
    opener.outcomes.append(sse(delta(content="ok")))
    nodes.TokenLabChat().run(
        prompt="x", model="Qwen3.8-27B", reasoning_effort="high", max_tokens=384_000, temperature=0.7, seed=0
    )
    body = opener.requests[0]["body"]
    assert body["reasoning_effort"] == "medium"
    assert body["max_tokens"] == 131_072


def test_chat_gemma_max_is_clamped(opener):
    opener.outcomes.append(sse(delta(content="ok")))
    nodes.TokenLabChat().run(prompt="x", model="Gemma-4-31B-IT", reasoning_effort="max", max_tokens=99_999,
                             temperature=0.7, seed=0)
    body = opener.requests[0]["body"]
    assert body["reasoning_effort"] == "high" and body["max_tokens"] == 32_768


def test_empty_answer_after_length_is_explained(opener):
    opener.outcomes.append(sse(delta(reasoning_content="long thoughts", finish_reason="length")))
    with pytest.raises(api.EmptyResponseError) as info:
        nodes.TokenLabChat().run(prompt="x", model="DeepSeek-V4.1-Flash", reasoning_effort="max", max_tokens=64,
                                 temperature=0.7, seed=0)
    assert "max_tokens" in str(info.value)


def test_missing_key_error(monkeypatch):
    monkeypatch.setattr(nodes, "CATALOG", catalog.ModelCatalog(fetch=None))
    with pytest.raises(api.MissingKeyError) as info:
        nodes.TokenLabChat().run(prompt="x", model="DeepSeek-V4.1-Flash", reasoning_effort="auto", max_tokens=64,
                                 temperature=0.7, seed=0)
    assert "notebooks.amd.com/tokenlab" in str(info.value)


def test_key_with_spaces_is_rejected(monkeypatch):
    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "two words")
    with pytest.raises(api.MissingKeyError):
        nodes.make_client()


def test_empty_prompt_rejected(opener):
    with pytest.raises(api.TokenLabError):
        nodes.TokenLabChat().run(prompt="  ", model="DeepSeek-V4.1-Flash", reasoning_effort="auto", max_tokens=64,
                                 temperature=0.7, seed=0)
    assert opener.requests == []


def test_prompt_writer(opener):
    opener.outcomes.append(sse(delta(content='Prompt: "A towering lighthouse,\nstorm clouds, golden dusk light"')))
    (prompt,) = nodes.TokenLabPromptWriter().run(
        idea="lighthouse in a storm", model="DeepSeek-V4.1-Flash", prompt_format="tags (SD 1.5, SDXL)",
        style="oil painting", reasoning_effort="none", max_tokens=512, temperature=0.9, seed=3,
        extra_instructions="no people",
    )
    assert prompt == "A towering lighthouse, storm clouds, golden dusk light"
    body = opener.requests[0]["body"]
    system = body["messages"][0]
    assert system["role"] == "system"
    assert "comma-separated" in system["content"] and "oil painting" in system["content"]
    assert "no people" in system["content"]
    assert body["messages"][1] == {"role": "user", "content": "Idea: lighthouse in a storm"}
    assert body["reasoning_effort"] == "none"


def test_image_caption_sends_png_data_url(opener):
    opener.outcomes.append(sse(delta(content="A red square.")))
    image = torch.zeros((1, 16, 16, 3))
    image[..., 0] = 1.0
    (caption,) = nodes.TokenLabImageCaption().run(
        image=image, model="Qwen3.8-27B", preset="short caption", instruction="ignored", batch="first image",
        reasoning_effort="max", max_tokens=256, temperature=0.3, seed=1,
    )
    assert caption == "A red square."
    body = opener.requests[0]["body"]
    content = body["messages"][0]["content"]
    assert content[0]["type"] == "text" and "short caption" in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert body["reasoning_effort"] == "xhigh"


def test_image_caption_default_instruction_and_each_mode(opener):
    opener.outcomes.extend([sse(delta(content="one")), sse(delta(content="two"))])
    (caption,) = nodes.TokenLabImageCaption().run(
        image=torch.zeros((2, 8, 8, 3)), model="DeepSeek-V4.1-Flash", preset="use instruction",
        instruction="Describe this image in detail.", batch="each image", reasoning_effort="auto",
        max_tokens=256, temperature=0.3, seed=1,
    )
    assert caption == "one\n\ntwo"
    assert len(opener.requests) == 2
    assert opener.requests[0]["body"]["messages"][0]["content"][0]["text"] == "Describe this image in detail."


def test_image_caption_rejects_text_only_model(opener):
    with pytest.raises(api.TokenLabError) as info:
        nodes.TokenLabImageCaption().run(
            image=torch.zeros((1, 8, 8, 3)), model="DeepSeek-V4-Flash", preset="tags", instruction="",
            batch="first image", reasoning_effort="auto", max_tokens=256, temperature=0.3, seed=1,
        )
    assert "does not accept images" in str(info.value)
    assert opener.requests == []


def test_start_model_refresh_without_key_does_not_fetch(monkeypatch):
    calls = []
    cat = catalog.ModelCatalog(fetch=lambda: calls.append(1) or {"data": []})
    monkeypatch.setattr(nodes, "CATALOG", cat)
    nodes.start_model_refresh()
    nodes.TokenLabChat.INPUT_TYPES()
    assert calls == []


def test_start_model_refresh_with_key_fetches_in_background(monkeypatch, live_models_payload):
    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", FAKE_KEY)
    cat = catalog.ModelCatalog(fetch=lambda: live_models_payload)
    monkeypatch.setattr(nodes, "CATALOG", cat)
    nodes.start_model_refresh()
    cat._thread.join(2)
    assert cat.is_live()
