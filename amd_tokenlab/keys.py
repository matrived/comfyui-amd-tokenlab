"""API key lookup.

The key is never a widget value: ComfyUI stores widget values in workflow
JSON files and in the metadata of every PNG it saves, so a key typed into a
node would leak whenever a workflow or an image is shared. The key is read
from, in order:

1. the ``AMD_TOKENLAB_API_KEY`` environment variable;
2. a key file in ComfyUI's user directory (``<ComfyUI>/user/amd_tokenlab_api_key.txt``
   by default, or wherever ``--user-directory`` points).

The key file sits at the top of the user directory, outside the per-user
folders (``user/default/...``) that ComfyUI serves over its ``/userdata`` HTTP
API, so it is not reachable through the web UI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

from . import KEY_PAGE_URL

ENV_VAR = "AMD_TOKENLAB_API_KEY"
KEY_FILE_NAME = "amd_tokenlab_api_key.txt"


@dataclass(frozen=True)
class ResolvedKey:
    key: Optional[str]
    source: str  # human-readable source, never the key itself

    def __bool__(self) -> bool:
        return bool(self.key)


def default_key_file() -> Optional[str]:
    """Path of the key file inside ComfyUI's user directory, if ComfyUI is loaded."""
    try:
        import folder_paths  # type: ignore  # provided by ComfyUI

        user_dir = folder_paths.get_user_directory()
    except Exception:
        return None
    if not user_dir:
        return None
    return os.path.join(user_dir, KEY_FILE_NAME)


def clean_key(raw: str) -> str:
    """Normalise a pasted key: trim, drop quotes and an accidental 'Bearer ' prefix."""
    key = raw.strip().strip('"').strip("'").strip()
    if key.lower().startswith("bearer "):
        key = key[7:].strip()
    return key


def is_plausible_key(key: str) -> bool:
    return bool(key) and all(33 <= ord(ch) <= 126 for ch in key)


def read_key_file(path: str) -> Optional[str]:
    """First non-empty, non-comment line of the key file, or None."""
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    return clean_key(line)
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        return None
    except OSError:
        return None
    return None


def resolve_api_key(
    environ: Optional[Mapping[str, str]] = None,
    key_file: Optional[str] = None,
) -> ResolvedKey:
    env = os.environ if environ is None else environ
    value = clean_key(env.get(ENV_VAR, "") or "")
    if value:
        return ResolvedKey(value, f"environment variable {ENV_VAR}")

    path = key_file if key_file is not None else default_key_file()
    if path:
        value = read_key_file(path)
        if value:
            return ResolvedKey(value, f"key file {path}")
    return ResolvedKey(None, "not found")


def missing_key_message() -> str:
    path = default_key_file() or f"<ComfyUI>/user/{KEY_FILE_NAME}"
    return (
        "AMD Token Lab API key not found. Get a free key at "
        f"{KEY_PAGE_URL}, then either set the {ENV_VAR} environment variable "
        f"before starting ComfyUI, or paste the key into the file {path} "
        "(one line). The key is deliberately not a node setting, so it never "
        "ends up in saved workflows or image metadata."
    )
