"""ComfyUI node classes (classic INPUT_TYPES / RETURN_TYPES API)."""

from __future__ import annotations

import logging
import time
from typing import Callable, List, Optional

from . import KEY_PAGE_URL, LOG_PREFIX
from .api import (
    ChatResult,
    EmptyResponseError,
    MissingKeyError,
    TokenLabClient,
    TokenLabError,
    build_chat_payload,
    image_message,
    text_message,
)
from .catalog import (
    EFFORT_CHOICES,
    MAX_TOKENS_LIMIT,
    ModelCatalog,
    clamp_max_tokens,
    resolve_effort,
)
from .images import image_to_data_urls
from .keys import ENV_VAR, KEY_FILE_NAME, is_plausible_key, missing_key_message, resolve_api_key
from .prompts import (
    CAPTION_INSTRUCTION_FIELD,
    CAPTION_PRESETS,
    DEFAULT_CAPTION_INSTRUCTION,
    DEFAULT_PROMPT_FORMAT,
    PROMPT_FORMATS,
    STYLE_NONE,
    STYLES,
    caption_instruction,
    clean_generated_prompt,
    prompt_writer_system,
    prompt_writer_user,
)

log = logging.getLogger(__name__)

CATEGORY = "AMD Token Lab"
SEED_MAX = 2_147_483_647
BATCH_FIRST = "first image"
BATCH_EACH = "each image"


# ------------------------------------------------------------- runtime ---
def _fetch_live_models() -> dict:
    resolved = resolve_api_key()
    if not resolved:
        raise MissingKeyError("no API key configured")
    return TokenLabClient(resolved.key).list_models()


CATALOG = ModelCatalog(fetch=_fetch_live_models)


def start_model_refresh() -> None:
    """Called once when ComfyUI loads the pack: fetch the live model list in the background."""
    resolved = resolve_api_key()
    if not resolved:
        log.info(
            "%s No API key found (set %s or create user/%s); using the built-in model list. "
            "Get a free key at %s.",
            LOG_PREFIX, ENV_VAR, KEY_FILE_NAME, KEY_PAGE_URL,
        )
        CATALOG.mark_checked()
        return
    log.info("%s Using the API key from the %s.", LOG_PREFIX, resolved.source)
    CATALOG.refresh_async()


def _interrupt_check() -> Optional[Callable[[], None]]:
    try:
        import comfy.model_management as mm  # type: ignore  # provided by ComfyUI
    except Exception:
        return None
    return getattr(mm, "throw_exception_if_processing_interrupted", None)


def make_client() -> TokenLabClient:
    resolved = resolve_api_key()
    if not resolved:
        raise MissingKeyError(missing_key_message())
    if not is_plausible_key(resolved.key):
        raise MissingKeyError(
            f"The AMD Token Lab API key from the {resolved.source} contains spaces or unusual characters. "
            f"Paste only the key itself (create one at {KEY_PAGE_URL})."
        )
    return TokenLabClient(resolved.key)


def run_chat(
    model: str,
    messages: List[dict],
    max_tokens: int,
    temperature: Optional[float],
    seed: Optional[int],
    effort_choice: str,
    client: Optional[TokenLabClient] = None,
) -> ChatResult:
    model = (model or "").strip()
    if not model:
        raise TokenLabError("Choose an AMD Token Lab model.")
    info = CATALOG.get(model)
    effort = resolve_effort(model, effort_choice, info)
    if effort_choice not in (None, "", "auto") and effort != effort_choice:
        if effort:
            log.info("%s %s does not support reasoning effort '%s'; using '%s'.", LOG_PREFIX, model, effort_choice, effort)
        else:
            log.info("%s %s does not take a reasoning effort; sending none.", LOG_PREFIX, model)
    tokens = clamp_max_tokens(model, max_tokens, info)
    if tokens < int(max_tokens):
        log.info("%s max_tokens %s is above the %s output limit; using %s.", LOG_PREFIX, max_tokens, model, tokens)
    payload = build_chat_payload(
        model,
        messages,
        max_tokens=tokens,
        temperature=temperature,
        seed=seed,
        reasoning_effort=effort,
    )
    client = client or make_client()
    started = time.monotonic()
    result = client.chat(payload, check_interrupt=_interrupt_check())
    log.info(
        "%s %s finished in %.1f s (finish_reason=%s, %d chars of text, %d chars of reasoning).",
        LOG_PREFIX, model, time.monotonic() - started, result.finish_reason, len(result.text), len(result.reasoning),
    )
    if not result.text:
        if result.finish_reason == "length":
            raise EmptyResponseError(
                f"{model} used all {tokens} output tokens before writing an answer "
                "(they went to reasoning). Raise max_tokens or lower the reasoning effort."
            )
        raise EmptyResponseError(f"{model} returned an empty answer. Try again, or try another model.")
    if result.finish_reason == "length":
        log.warning("%s The answer from %s was cut off at max_tokens=%s.", LOG_PREFIX, model, tokens)
    return result


# --------------------------------------------------------- input helpers ---
def _model_input(choices: List[str], tooltip: str):
    return (choices, {"default": choices[0], "tooltip": tooltip})


def _effort_input():
    return (
        EFFORT_CHOICES,
        {
            "default": "auto",
            "tooltip": (
                "How much the model thinks before answering. 'auto' sends nothing and uses the model's default. "
                "Levels a model does not support are mapped to the nearest supported one "
                "(for example Qwen3.8: high -> medium, max -> xhigh)."
            ),
        },
    )


def _max_tokens_input(default: int, advanced: bool = False):
    opts = {
        "default": default,
        "min": 16,
        "max": MAX_TOKENS_LIMIT,
        "step": 16,
        "tooltip": (
            "Upper limit for generated tokens, including reasoning. "
            "Values above a model's output limit are lowered automatically."
        ),
    }
    if advanced:
        opts["advanced"] = True
    return ("INT", opts)


def _temperature_input(default: float, advanced: bool = False):
    opts = {
        "default": default,
        "min": 0.0,
        "max": 2.0,
        "step": 0.05,
        "round": 0.01,
        "tooltip": "Randomness of the output: lower is more focused, higher is more varied.",
    }
    if advanced:
        opts["advanced"] = True
    return ("FLOAT", opts)


def _seed_input():
    return (
        "INT",
        {
            "default": 0,
            "min": 0,
            "max": SEED_MAX,
            "control_after_generate": True,
            "tooltip": (
                "Sent to the model as a sampling seed (best effort). Change it, or let ComfyUI randomize it, "
                "to get a new answer for the same inputs; keep it fixed to reuse the cached answer."
            ),
        },
    )


def _validate_model(model) -> object:
    if model is None:  # linked input, checked at run time
        return True
    if not isinstance(model, str) or not model.strip():
        return "Choose an AMD Token Lab model."
    return True


_ALIASES = ["amd", "token lab", "tokenlab", "llm", "deepseek", "qwen", "gemma", "minicpm"]


# ----------------------------------------------------------------- nodes ---
class TokenLabChat:
    """Send a prompt to an AMD Token Lab chat model."""

    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "reasoning")
    OUTPUT_TOOLTIPS = ("The model's answer.", "The model's reasoning text, when the model returns one.")
    DESCRIPTION = (
        "Chat with a model on AMD Token Lab (free OpenAI-compatible API). Needs an API key in the "
        f"{ENV_VAR} environment variable; get one at {KEY_PAGE_URL}."
    )
    SEARCH_ALIASES = _ALIASES + ["chat", "text generation", "ask"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Your message to the model."}),
                "model": _model_input(CATALOG.chat_model_ids(), "AMD Token Lab model."),
                "reasoning_effort": _effort_input(),
                "max_tokens": _max_tokens_input(4096),
                "temperature": _temperature_input(0.7),
                "seed": _seed_input(),
            },
            "optional": {
                "system_prompt": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "Optional instructions that set the model's behaviour."},
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        # Accept models that are not in the current dropdown (e.g. a workflow saved
        # while the live list had a newer model); the API reports unknown names.
        return _validate_model(model)

    def run(self, prompt, model, reasoning_effort, max_tokens, temperature, seed, system_prompt=""):
        if not (prompt or "").strip():
            raise TokenLabError("The prompt is empty. Type a message for the model.")
        messages = []
        if (system_prompt or "").strip():
            messages.append(text_message("system", system_prompt.strip()))
        messages.append(text_message("user", prompt))
        result = run_chat(model, messages, max_tokens, temperature, seed, reasoning_effort)
        return (result.text, result.reasoning)


class TokenLabPromptWriter:
    """Expand a short idea into a detailed text-to-image prompt."""

    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    OUTPUT_TOOLTIPS = ("A detailed image prompt; connect it to the text input of CLIP Text Encode.",)
    DESCRIPTION = (
        "Turns a short idea into a detailed prompt for FLUX / Stable Diffusion style image models, using an "
        f"AMD Token Lab model. Needs an API key in {ENV_VAR}; get one at {KEY_PAGE_URL}."
    )
    SEARCH_ALIASES = _ALIASES + ["prompt", "prompt enhancer", "prompt generator", "expand prompt"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "idea": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "a lighthouse on a rocky cliff during a storm at dusk",
                        "tooltip": "A few words describing the picture you want.",
                    },
                ),
                "model": _model_input(CATALOG.chat_model_ids(), "AMD Token Lab model that writes the prompt."),
                "prompt_format": (
                    list(PROMPT_FORMATS),
                    {
                        "default": DEFAULT_PROMPT_FORMAT,
                        "tooltip": "Natural sentences suit FLUX / SD3; comma-separated tags suit SD 1.5 / SDXL.",
                    },
                ),
                "style": (STYLES, {"default": STYLE_NONE, "tooltip": "Optional art style to aim for."}),
                "reasoning_effort": _effort_input(),
                "max_tokens": _max_tokens_input(4096, advanced=True),
                "temperature": _temperature_input(0.9, advanced=True),
                "seed": _seed_input(),
            },
            "optional": {
                "extra_instructions": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Optional extra requirements, e.g. 'no people, wide shot, warm colours'.",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        return _validate_model(model)

    def run(self, idea, model, prompt_format, style, reasoning_effort, max_tokens, temperature, seed,
            extra_instructions=""):
        if not (idea or "").strip():
            raise TokenLabError("The idea is empty. Describe the picture you want in a few words.")
        messages = [
            text_message("system", prompt_writer_system(prompt_format, style, extra_instructions)),
            text_message("user", prompt_writer_user(idea)),
        ]
        result = run_chat(model, messages, max_tokens, temperature, seed, reasoning_effort)
        prompt = clean_generated_prompt(result.text)
        if not prompt:
            raise EmptyResponseError(f"{model} returned an empty prompt. Try again or pick another model.")
        return (prompt,)


class TokenLabImageCaption:
    """Describe, caption or tag an image with an AMD Token Lab vision model."""

    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("caption",)
    OUTPUT_TOOLTIPS = ("The model's description of the image (one paragraph per image in 'each image' mode).",)
    DESCRIPTION = (
        "Describes, captions or tags an image with an AMD Token Lab vision model. Needs an API key in "
        f"{ENV_VAR}; get one at {KEY_PAGE_URL}."
    )
    SEARCH_ALIASES = _ALIASES + ["caption", "describe image", "vision", "vlm", "tagger", "image to prompt"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Image (or batch) to describe."}),
                "model": _model_input(CATALOG.vision_model_ids(), "AMD Token Lab model that accepts images."),
                "preset": (
                    list(CAPTION_PRESETS),
                    {
                        "default": CAPTION_INSTRUCTION_FIELD,
                        "tooltip": "'use instruction' sends the instruction below; the other presets replace it.",
                    },
                ),
                "instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_CAPTION_INSTRUCTION,
                        "tooltip": "What to ask about the image (used when preset is 'use instruction').",
                    },
                ),
                "batch": (
                    [BATCH_FIRST, BATCH_EACH],
                    {
                        "default": BATCH_FIRST,
                        "tooltip": (
                            "For image batches: caption only the first image, or each image with one request per "
                            "image (captions joined by blank lines, up to 16 images)."
                        ),
                    },
                ),
                "reasoning_effort": _effort_input(),
                "max_tokens": _max_tokens_input(4096, advanced=True),
                "temperature": _temperature_input(0.3, advanced=True),
                "seed": _seed_input(),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        return _validate_model(model)

    def run(self, image, model, preset, instruction, batch, reasoning_effort, max_tokens, temperature, seed):
        info = CATALOG.get(model)
        if info is not None and not info.vision:
            vision = ", ".join(CATALOG.vision_model_ids())
            raise TokenLabError(f"{model} does not accept images. Pick a vision model: {vision}.")
        question = caption_instruction(preset, instruction)
        urls = image_to_data_urls(image, mode="each" if batch == BATCH_EACH else "first")
        captions = []
        for url in urls:
            result = run_chat(model, [image_message(question, [url])], max_tokens, temperature, seed, reasoning_effort)
            captions.append(result.text)
        return ("\n\n".join(captions),)


NODE_CLASS_MAPPINGS = {
    "AMDTokenLabChat": TokenLabChat,
    "AMDTokenLabPromptWriter": TokenLabPromptWriter,
    "AMDTokenLabImageCaption": TokenLabImageCaption,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AMDTokenLabChat": "Token Lab Chat",
    "AMDTokenLabPromptWriter": "Token Lab Prompt Writer",
    "AMDTokenLabImageCaption": "Token Lab Image Caption",
}
