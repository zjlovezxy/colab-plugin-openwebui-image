# colab-plugin-openwebui-image

A [Colab Playground](https://github.com/scarletkc/colab-playground) plugin that launches **Open WebUI** pre-connected to any **Hugging Face** diffusion model (`diffusers`), with safety checker disabled so you can generate uncensored images directly by chatting.

## Recommended Uncensored Default & Alternatives

| Model | Style | Recommended GPU | Notes |
|---|---|---|---|
| `SG161222/RealVisXL_V5.0` *(default)* | Photorealistic | T4 / L4 / A100 | Uncensored SDXL, sharp details, fits 16 GB T4 |
| `RunDiffusion/Juggernaut-XL-v9` | Photorealistic / Cinematic | T4 / L4 / A100 | Popular all-around SDXL photorealism |
| `cagliostrolab/animagine-xl-3.1` | Anime / Illustration | T4 / L4 / A100 | Uncensored anime SDXL |
| `OnomaAIResearch/Illustrious-XL-v1.0` | Anime / Illustration | T4 / L4 / A100 | High-detail illustration SDXL |

## Chat-to-Image & Image Editing Usage

Once the plugin reaches **ready**, turn on **Forward** and click **Open in browser**.
- **Text-to-Image:** Type your prompt in the chat box and send.
- **Image Editing (Image-to-Image):** Drag/upload an image into the chat box, type your modification prompt (e.g. `cyberpunk neon lighting, silver hair`), and send. It automatically switches to `img2img` using the same model in VRAM.

Optional inline parameters in your chat message:
- `--strength 0.65` — edit strength for uploaded images (`0.05`–`1.0`, lower keeps more of the original)
- `--steps 30` — override inference steps
- `--cfg 7.0` — override guidance scale
- `--seed 42` — fix random seed
- `--size 896x1152` — override width×height
- `--neg blurry, watermark` — override negative prompt

## What it does on the runtime

- **Downloads & installs:** Installs `diffusers`, `transformers`, `accelerate`, `safetensors`, `fastapi`, `uvicorn`, `pillow` in the VM's Python, installs `open-webui==0.6.5` in `/content/openwebui-venv`, and downloads the selected Hugging Face model.
- **Ports served:**
  - `127.0.0.1:<port>` (default `3000`): Open WebUI web interface (forwarded by Colab Playground).
  - `127.0.0.1:8000` (internal only): Local OpenAI-compatible diffusion backend (`/v1/chat/completions` + `/v1/images/generations`).
- **Token handling:** If you saved a Hugging Face token (`needs = ["hf_token"]`), it is passed only to `DiffusionPipeline.from_pretrained(..., token=...)` for gated/private models and never logged.
- **Idle shutdown:** Touches `$PLUGIN_HEARTBEAT` during setup, model download, and active image generation. When idle, Colab's idle auto-stop works normally.
