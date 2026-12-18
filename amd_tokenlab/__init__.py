"""Core helpers for the AMD Token Lab ComfyUI nodes.

Nothing in this package imports ComfyUI modules at import time, so it can be
unit-tested on its own.
"""

__version__ = "1.0.2"

DEFAULT_BASE_URL = "https://api.tokenlab.amd.com/v1"
KEY_PAGE_URL = "https://notebooks.amd.com/tokenlab"
SOURCE_TAG = "comfyui"
USER_AGENT = f"comfyui-amd-tokenlab/{__version__}"
LOG_PREFIX = "[AMD Token Lab]"
