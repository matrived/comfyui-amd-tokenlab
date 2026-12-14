"""AMD Token Lab nodes for ComfyUI: chat, prompt writing and image captioning
with the free AMD Token Lab API (https://notebooks.amd.com/tokenlab)."""

from .amd_tokenlab import __version__
from .amd_tokenlab.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, start_model_refresh

# Serves web/docs/<NodeName>.md, the help pages shown in ComfyUI's node info panel.
WEB_DIRECTORY = "./web"

start_model_refresh()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY", "__version__"]
