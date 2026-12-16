# AMD Token Lab nodes for ComfyUI

Chat, prompt-writing and image-captioning nodes for ComfyUI, powered by [AMD Token Lab](https://notebooks.amd.com/tokenlab): a free, OpenAI-compatible API from the AMD AI Developer Program that serves DeepSeek, Qwen, Gemma and MiniCPM models.

- **Token Lab Chat**: send a prompt to any Token Lab chat model and get the answer (and the model's reasoning) as text.
- **Token Lab Prompt Writer**: turn a few words into a detailed prompt for FLUX / Stable Diffusion style image models, ready to plug into **CLIP Text Encode**.
- **Token Lab Image Caption**: describe, caption or tag any IMAGE with a vision model.

No Python packages to install: the nodes use only the Python standard library plus what ComfyUI already ships.

![Prompt Writer example](example_workflows/tokenlab-prompt-writer-to-image.jpg)

## Install

**ComfyUI-Manager**: open *Manager → Custom Nodes Manager*, search for **AMD Token Lab**, click *Install*, then restart ComfyUI.

**comfy-cli**:

```bash
comfy node install comfyui-amd-tokenlab
```

**Manually**:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/matrived/comfyui-amd-tokenlab.git
```

Restart ComfyUI. The nodes appear under **AMD Token Lab** in the node menu (double-click the canvas and search for "Token Lab").

## Get an API key

1. Go to <https://notebooks.amd.com/tokenlab> and sign in with the AMD AI Developer Program (free).
2. Create an API key.

AMD Token Lab is free; each key has a rate limit and a usage-point allowance — see <https://notebooks.amd.com/tokenlab>.

## Give the key to ComfyUI

The nodes look for the key in this order:

1. **Environment variable `AMD_TOKENLAB_API_KEY`** (recommended). Set it before starting ComfyUI:

   ```bash
   # Linux / macOS
   export AMD_TOKENLAB_API_KEY="your-key"
   python main.py
   ```

   ```bat
   :: Windows (portable build): add this line near the top of run_nvidia_gpu.bat / run_cpu.bat
   set AMD_TOKENLAB_API_KEY=your-key
   ```

   ```powershell
   # Windows, permanently for your user account (restart ComfyUI afterwards)
   setx AMD_TOKENLAB_API_KEY "your-key"
   ```

2. **Key file** `amd_tokenlab_api_key.txt` in ComfyUI's `user` folder (`ComfyUI/user/amd_tokenlab_api_key.txt`, or inside the folder given with `--user-directory`). Put the key on the first line. Lines starting with `#` are ignored. The file is read on every run, so you do not need to restart ComfyUI after creating it.

The console prints which source was used (never the key itself), for example `[AMD Token Lab] Using the API key from the environment variable AMD_TOKENLAB_API_KEY.`

### Why the key is not a node setting

ComfyUI saves every widget value into the workflow `.json` file **and into the metadata of every PNG it saves**. A key typed into a node would travel with every workflow and image you share. That is why these nodes have no key field: the key stays in your environment or in a file in your `user` folder, which ComfyUI does not serve to the browser (it sits outside the per-user folders exposed by the `/userdata` API). Do not paste your key into a text node or primitive either, for the same reason.

## Nodes

All nodes are in the **AMD Token Lab** category. Each node also has a help page in ComfyUI's node info panel.

### Token Lab Chat

| Input | Type | Notes |
| --- | --- | --- |
| prompt | STRING (multiline) | Your message. |
| model | list | Token Lab chat models (see below). |
| reasoning_effort | auto / none / low / medium / high / max | **auto** sends nothing (model default). Adjusted per model, see below. |
| max_tokens | INT | Upper limit for output tokens, including reasoning; lowered automatically to the model's limit. |
| temperature | FLOAT 0–2 | Randomness. |
| seed | INT | Sampling seed (best effort). Change or randomize it to get a new answer; keep it fixed to reuse ComfyUI's cached result. |
| system_prompt | STRING (optional) | Instructions for the model. |

| Output | Type |
| --- | --- |
| text | STRING: the answer |
| reasoning | STRING: the reasoning text when the model returns one, otherwise empty |

### Token Lab Prompt Writer

| Input | Type | Notes |
| --- | --- | --- |
| idea | STRING (multiline) | A few words describing the picture. |
| model | list | Any chat model. |
| prompt_format | natural language (Flux, SD3) / tags (SD 1.5, SDXL) / short (one sentence) | Shape of the prompt. |
| style | list | Optional style (photorealistic, anime, oil painting, pixel art, ...); "none" lets the model decide. |
| reasoning_effort, max_tokens, temperature, seed | | As above (max_tokens and temperature are under *advanced inputs*). |
| extra_instructions | STRING (optional) | E.g. "no people, wide shot". |

| Output | Type |
| --- | --- |
| prompt | STRING: one clean line, no quotes or labels; connect it to the `text` input of **CLIP Text Encode** |

### Token Lab Image Caption

| Input | Type | Notes |
| --- | --- | --- |
| image | IMAGE | Any image or batch. |
| model | list | Only models that accept images. |
| preset | use instruction / detailed description / short caption / tags / image-generation prompt | "use instruction" sends the instruction field; the others replace it. |
| instruction | STRING | Default: "Describe this image in detail." |
| batch | first image / each image | **first image** (default) captions only the first image of a batch. **each image** sends one request per image (up to 16) and joins the captions with blank lines. |
| reasoning_effort, max_tokens, temperature, seed | | As above. |

| Output | Type |
| --- | --- |
| caption | STRING |

Images are sent as PNG data URLs; anything larger than 1536 px on the longest side is scaled down first (aspect ratio kept) and alpha is dropped.

## Models

The model lists are loaded from Token Lab (`GET /v1/models`) in the background when ComfyUI starts, so new models show up automatically; press **R** in ComfyUI to refresh node definitions. Without a key, or offline, this built-in list is used:

| Model | Accepts images | Max output tokens | Reasoning effort sent |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | yes | 384,000 | as picked |
| DeepSeek-V4-Flash | no | 384,000 | as picked |
| Qwen3.8-27B | yes | 131,072 | high → medium, max → xhigh |
| Qwen4-35B-A3B | yes | 262,144 | as picked |
| Gemma-4-31B-IT | yes | 32,768 | max → high |
| MiniCPM-V-4.7-35B-A3B | yes | 32,768 | as picked |
| MiniCPM-V-4.7-1B | yes | 32,768 | as picked |
| MiniCPM5-2B | no | 131,072 | as picked |

With **auto**, no reasoning effort is sent at all. Workflows that name a model missing from the current list still run; Token Lab reports an error if the model no longer exists.

## Example workflows

Open them from the **Templates** panel (left sidebar, or *Workflow → Browse Templates*) under **Extensions → comfyui-amd-tokenlab** (they live in [`example_workflows/`](example_workflows)):

- **tokenlab-prompt-writer-to-image**: Prompt Writer → CLIP Text Encode → the default Z-Image Turbo text-to-image graph. Leave the Prompt Writer seed on *randomize* to get a new prompt (and picture) on every run.
- **tokenlab-caption-an-image**: Load Image → Image Caption → Preview as Text.

## Troubleshooting

| Message | What to do |
| --- | --- |
| API key not found | Set `AMD_TOKENLAB_API_KEY` and restart ComfyUI, or create `ComfyUI/user/amd_tokenlab_api_key.txt`. |
| did not accept the API key (HTTP 401/403) | The key is wrong or was revoked: create a new one at <https://notebooks.amd.com/tokenlab>. |
| not accepting more requests from this key (HTTP 429) | The node already retried once. Wait a little and queue again; see the allowance note above. |
| temporarily unavailable (HTTP 502/503/504) | Retried once already; try again shortly or pick another model. |
| used all N output tokens before writing an answer | The model spent the budget on reasoning: raise `max_tokens` or lower `reasoning_effort`. |
| No response within N s | Try again; for very long answers set `AMD_TOKENLAB_TIMEOUT` (seconds, default 300). |
| Could not connect | Check the network. Behind a proxy, set `HTTPS_PROXY` before starting ComfyUI. |

Press **Cancel** in ComfyUI to stop a running request.

### Advanced settings (environment variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `AMD_TOKENLAB_API_KEY` | – | API key. |
| `AMD_TOKENLAB_TIMEOUT` | 300 | Seconds to wait for data from the API before giving up. |
| `AMD_TOKENLAB_BASE_URL` | `https://api.tokenlab.amd.com/v1` | API endpoint (for testing). |

## Privacy

- Your prompts, images and the key go only to `api.tokenlab.amd.com`. Requests carry a `User-Agent: comfyui-amd-tokenlab/<version>` and an `X-Source: comfyui` header so Token Lab can tell traffic from this integration apart; nothing else is collected and there is no telemetry.
- The key is never written to workflows, image metadata or the console log.

## Development

```bash
# unit tests (mocked HTTP, no key needed); run with ComfyUI's Python so torch/numpy/Pillow are available
python -m pytest tests

# end-to-end against a running ComfyUI that has the pack installed and AMD_TOKENLAB_API_KEY set
python scripts/e2e_comfyui.py --url http://127.0.0.1:8188
```

The nodes use ComfyUI's classic node API (`INPUT_TYPES` / `RETURN_TYPES`), which every ComfyUI release supports.

## License

[MIT](LICENSE) © Maharshi Trivedi
