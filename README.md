# ComfyUI-GGUF-QwenImage21

A small add-on for [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) or
[ComfyUI-GGUF-Loader](https://github.com/ChrisColeTech/ComfyUI-GGUF-Loader) that lets `UnetLoaderGGUF`
load Qwen-Image-2.1 DiT GGUFs. It adds no nodes. Based on the Qwen-Image-2.1 changes in
[leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF).

| GGUF | Without this add-on |
|---|---|
| `general.architecture = qwen_image21` | `ValueError: Unexpected architecture type in GGUF file: 'qwen_image21'` |
| no architecture metadata (stable-diffusion.cpp style, e.g. unsloth, leejet) | `ValueError: This model is not currently supported - (Unknown model architecture!)` |
| 1D norm weights quantized (some stable-diffusion.cpp builds) | the quantized norms reach ComfyUI's ops and fail |

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/sters/ComfyUI-GGUF-QwenImage21
```

One of the two must also be installed. Restart ComfyUI; the console shows
`[GGUF-QwenImage21] ComfyUI-GGUF patched for Qwen-Image-2.1 DiT GGUFs.`

## Usage

Put the Qwen-Image-2.1 GGUF in `models/diffusion_models/` (or `models/unet/`) and load it with `UnetLoaderGGUF`.
ComfyUI detects the 2.1 architecture from the weights, as it does for safetensors.

## How it works

- adds `qwen_image21` to ComfyUI-GGUF's accepted image architectures
- adds a detector for GGUFs without metadata (`img_in`, `txt_in.in_layer`, `txt_in.text_norm`)
- dequantizes quantized 1D tensors of Qwen-Image DiTs at load, as ComfyUI-GGUF already does for BF16
