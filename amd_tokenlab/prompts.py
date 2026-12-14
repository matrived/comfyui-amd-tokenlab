"""Built-in instructions for the Prompt Writer and Image Caption nodes."""

from __future__ import annotations

import re
from typing import Optional

# ---------------------------------------------------------- prompt writer ---
PROMPT_WRITER_SYSTEM = """You are an expert prompt writer for text-to-image diffusion models such as FLUX, Stable Diffusion XL and Stable Diffusion 3.
Turn the user's short idea into one detailed image-generation prompt.

Guidelines:
- Start with the main subject, then describe action or pose, setting and background, composition and camera framing, lighting, colour palette, mood, and the medium or art style.
- Use concrete, visible details. Leave out story, dialogue, sounds, smells and anything a camera could not see.
- Keep everything the user asked for and never contradict it. Where the idea is vague, choose tasteful specific details.
- Do not put text, letters or logos in the image unless the user asks for them.
- Output only the finished prompt: no preface, no explanation, no headings, no quotes, no markdown and no label such as "Prompt:"."""

PROMPT_FORMATS = {
    "natural language (Flux, SD3)": (
        "Write the prompt as one flowing paragraph of natural-language sentences, roughly 60 to 120 words."
    ),
    "tags (SD 1.5, SDXL)": (
        "Write the prompt as a single line of comma-separated keywords and short phrases, most important first, "
        "roughly 25 to 50 items. Do not use weights or parentheses."
    ),
    "short (one sentence)": "Write the prompt as one vivid sentence of at most 35 words.",
}
DEFAULT_PROMPT_FORMAT = "natural language (Flux, SD3)"

STYLE_NONE = "none (model decides)"
STYLES = [
    STYLE_NONE,
    "photorealistic",
    "cinematic film still",
    "studio product photo",
    "portrait photography",
    "anime",
    "digital illustration",
    "concept art",
    "fantasy art",
    "oil painting",
    "watercolor",
    "pencil sketch",
    "ink line art",
    "3D render",
    "low-poly 3D",
    "isometric",
    "pixel art",
    "vector flat design",
    "cyberpunk",
    "vintage film photo",
]


def prompt_writer_system(prompt_format: str, style: str, extra: str = "") -> str:
    parts = [PROMPT_WRITER_SYSTEM, PROMPT_FORMATS.get(prompt_format, PROMPT_FORMATS[DEFAULT_PROMPT_FORMAT])]
    if style and style != STYLE_NONE:
        parts.append(f"Render the image in this style: {style}. Make the style clear in the prompt.")
    extra = (extra or "").strip()
    if extra:
        parts.append(f"Additional requirements from the user: {extra}")
    return "\n\n".join(parts)


def prompt_writer_user(idea: str) -> str:
    return f"Idea: {idea.strip()}"


_LABEL = re.compile(r"^\s*(?:\*\*)?(?:final\s+)?(?:image\s+)?prompt(?:\*\*)?\s*:\s*", re.IGNORECASE)


def clean_generated_prompt(text: str) -> str:
    """Strip wrappers models sometimes add, and flatten to a single line."""
    text = (text or "").strip()
    fence = re.match(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    text = _LABEL.sub("", text, count=1)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    text = re.sub(r"\s*\n+\s*", " ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


# ---------------------------------------------------------- image caption ---
CAPTION_INSTRUCTION_FIELD = "use instruction"
DEFAULT_CAPTION_INSTRUCTION = "Describe this image in detail."
CAPTION_PRESETS = {
    CAPTION_INSTRUCTION_FIELD: None,
    "detailed description": DEFAULT_CAPTION_INSTRUCTION,
    "short caption": (
        "Write one short caption for this image: a single sentence of at most 20 words. Output only the caption."
    ),
    "tags": (
        "List 15 to 30 comma-separated tags for this image covering subject, objects, setting, style, colours, "
        "lighting and mood. Output only the tags, on one line."
    ),
    "image-generation prompt": (
        "Write a detailed text-to-image prompt that would recreate this image: subject, composition, setting, "
        "lighting, colours, style and medium. Output only the prompt, as one paragraph."
    ),
}


def caption_instruction(preset: str, instruction: Optional[str]) -> str:
    text = CAPTION_PRESETS.get(preset)
    if text:
        return text
    instruction = (instruction or "").strip()
    return instruction or DEFAULT_CAPTION_INSTRUCTION
