# Token Lab Image Caption

Describes, captions or tags an image with a vision model on [AMD Token Lab](https://notebooks.amd.com/tokenlab). Useful for dataset captions, alt text, tagging, or turning an existing picture into a prompt you can edit and re-generate.

AMD Token Lab is free; each key has a rate limit and a usage-point allowance — see https://notebooks.amd.com/tokenlab.

## Inputs

| Input | Description |
| --- | --- |
| **image** | Any IMAGE: from Load Image, a VAE Decode, and so on. |
| **model** | Only models that accept images are listed. |
| **preset** | **use instruction** sends the instruction below. The other presets replace it: **detailed description**, **short caption** (one sentence), **tags** (comma-separated), **image-generation prompt** (a prompt that would recreate the image). |
| **instruction** | What to ask about the image. Default: "Describe this image in detail." |
| **batch** | **first image**: caption only the first image of a batch. **each image**: one request per image (up to 16), captions joined by blank lines. |
| **reasoning_effort** | **auto** (model default) or none, low, medium, high, max, adjusted per model. |
| **max_tokens** | Upper limit for generated tokens, including reasoning (advanced). |
| **temperature** | Lower values give more literal descriptions (advanced). |
| **seed** | Change or randomize it to get a new caption for the same image. |

## Output

| Output | Description |
| --- | --- |
| **caption** | The model's answer as text. |

## Vision models

| Model | Max output tokens |
| --- | --- |
| DeepSeek-V4.1-Flash | 384,000 |
| Qwen3.8-27B | 131,072 |
| Qwen4-35B-A3B | 262,144 |
| Gemma-4-31B-IT | 32,768 |
| MiniCPM-V-4.7-35B-A3B | 32,768 |
| MiniCPM-V-4.7-1B | 32,768 |

The image is sent as a PNG. Images larger than 1536 pixels on the longest side are scaled down first (aspect ratio kept); alpha is dropped.

## API key

Set the `AMD_TOKENLAB_API_KEY` environment variable before starting ComfyUI, or put the key in `amd_tokenlab_api_key.txt` in ComfyUI's `user` folder. Get a free key at https://notebooks.amd.com/tokenlab. The key is not a node setting, so it never ends up in saved workflows or image metadata.
