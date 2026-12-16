# Token Lab Prompt Writer

Turns a short idea ("a lighthouse in a storm") into a detailed prompt for text-to-image models such as FLUX, Stable Diffusion XL or Stable Diffusion 3, using a model on [AMD Token Lab](https://notebooks.amd.com/tokenlab).

Connect the **prompt** output to the `text` input of a **CLIP Text Encode** node (drag the output onto the text box). Leave **seed** on randomize to get a fresh prompt every run, or set it to fixed to keep the current one.

AMD Token Lab is free; each key has a rate limit and a usage-point allowance — see https://notebooks.amd.com/tokenlab.

## Inputs

| Input | Description |
| --- | --- |
| **idea** | A few words describing the picture you want. |
| **model** | The Token Lab model that writes the prompt. |
| **prompt_format** | **natural language (Flux, SD3)**: one descriptive paragraph. **tags (SD 1.5, SDXL)**: comma-separated keywords. **short (one sentence)**: a single vivid sentence. |
| **style** | Optional art style, such as photorealistic, anime, oil painting or pixel art. **none** lets the model decide. |
| **reasoning_effort** | **auto** (model default) or none, low, medium, high, max. Prompt writing rarely needs much reasoning; **none** or **low** is quickest. |
| **max_tokens** | Upper limit for generated tokens, including reasoning (advanced). |
| **temperature** | Higher values give more varied prompts (advanced). |
| **seed** | Change or randomize it for a new prompt from the same idea. |
| **extra_instructions** *(optional)* | Extra requirements, for example "no people, wide shot, warm colours". |

## Output

| Output | Description |
| --- | --- |
| **prompt** | The finished prompt as one line of text, with no quotes, labels or markdown. |

## Models and reasoning effort

Any Token Lab chat model works. Reasoning effort is adjusted per model: Qwen3.8-27B maps high → medium and max → xhigh; Gemma-4-31B-IT maps max → high; DeepSeek V4.x, Qwen4 and MiniCPM take the level you pick. **auto** sends nothing.

## API key

Set the `AMD_TOKENLAB_API_KEY` environment variable before starting ComfyUI, or put the key in `amd_tokenlab_api_key.txt` in ComfyUI's `user` folder. Get a free key at https://notebooks.amd.com/tokenlab. The key is not a node setting, so it never ends up in saved workflows or image metadata.
