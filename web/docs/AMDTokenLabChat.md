# Token Lab Chat

Sends a prompt to a chat model on [AMD Token Lab](https://notebooks.amd.com/tokenlab) and returns the answer as text. Use it for any text task inside a workflow: rewriting, translating, summarising, brainstorming, or producing text for other nodes.

AMD Token Lab is free; each key has a rate limit and a usage-point allowance — see https://notebooks.amd.com/tokenlab.

## Inputs

| Input | Description |
| --- | --- |
| **prompt** | Your message to the model. |
| **model** | The Token Lab model to use (see the table below). The list is loaded from Token Lab when ComfyUI starts; press **R** to refresh node definitions. |
| **reasoning_effort** | How much the model thinks before answering. **auto** sends nothing, so the model uses its default. Other levels: none, low, medium, high, max. |
| **max_tokens** | Upper limit for generated tokens, including reasoning. Values above a model's limit are lowered automatically. |
| **temperature** | Randomness: lower is more focused, higher is more varied. |
| **seed** | Sent to the model as a sampling seed (best effort). Change it (or set it to randomize) to get a new answer; keep it fixed to reuse the cached answer. |
| **system_prompt** *(optional)* | Instructions that set the model's behaviour, for example "Answer in one sentence." |

## Outputs

| Output | Description |
| --- | --- |
| **text** | The model's answer. |
| **reasoning** | The model's reasoning text, when the model returns one (empty otherwise). |

## Models

| Model | Accepts images | Max output tokens |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | yes | 384,000 |
| DeepSeek-V4-Flash | no | 384,000 |
| Qwen3.8-27B | yes | 131,072 |
| Qwen4-35B-A3B | yes | 262,144 |
| Gemma-4-31B-IT | yes | 32,768 |
| MiniCPM-V-4.7-35B-A3B | yes | 32,768 |
| MiniCPM-V-4.7-1B | yes | 32,768 |
| MiniCPM5-2B | no | 131,072 |

The live list from Token Lab may contain newer models.

## Reasoning effort per model

| Model | What is sent |
| --- | --- |
| DeepSeek V4.x, MiniCPM | the level you pick |
| Qwen4-35B-A3B | none, low and high as picked; **medium → low**, **max → xhigh** |
| Qwen3.8-27B | none, low and medium as picked; **high → medium**, **max → xhigh** |
| Gemma-4-31B-IT | none, low, medium and high as picked; **max → high** |

With **auto**, no reasoning effort is sent at all.

## API key

The node reads the key from the `AMD_TOKENLAB_API_KEY` environment variable, or from the file `amd_tokenlab_api_key.txt` in ComfyUI's `user` folder. Get a free key at https://notebooks.amd.com/tokenlab.

The key is deliberately **not** a node setting: ComfyUI saves node settings into workflow files and into the metadata of every image it saves, so a key typed into a node would be shared along with them.

## Troubleshooting

- **API key not found**: set `AMD_TOKENLAB_API_KEY` and restart ComfyUI, or create the key file.
- **HTTP 401**: the key was not accepted; create a new one at https://notebooks.amd.com/tokenlab.
- **HTTP 429**: the key is sending requests too quickly or has used its allowance; wait and queue again.
- **Empty answer, finish_reason=length**: the model spent all tokens on reasoning; raise **max_tokens** or lower **reasoning_effort**.
