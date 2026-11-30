"""
Add-on for city96/ComfyUI-GGUF: loads Qwen-Image-2.1 DiT GGUFs through the stock `UnetLoaderGGUF` node.
Adds no nodes. Based on the Qwen-Image-2.1 changes in leejet/ComfyUI-GGUF.
"""
import importlib
import logging
import sys
import types

import torch

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

TAG = "[GGUF-QwenImage21]"
ARCH = "qwen_image21"


def _find_loader():
    # Look only at real module attributes (__dict__): some modules, e.g. torch.ops namespaces,
    # answer hasattr() for any name.
    for m in list(sys.modules.values()):
        if not isinstance(m, types.ModuleType):
            continue
        d = m.__dict__
        path = (d.get("__file__") or "").replace("\\", "/")
        if path.endswith("/loader.py") and "gguf_sd_loader" in d and "IMG_ARCH_LIST" in d:
            return m
    return None


def _make_sd_loader(orig, loader):
    # stable-diffusion.cpp builds may quantize 1D norm weights; ComfyUI-GGUF only dequantizes 1D BF16 tensors.
    def gguf_sd_loader(*args, **kwargs):
        sd, extra = orig(*args, **kwargs)
        if extra.get("arch_str") in ("qwen_image", ARCH):
            for k, v in sd.items():
                if loader.is_quantized(v) and len(v.tensor_shape) <= 1:
                    sd[k] = loader.dequantize_tensor(v, dtype=torch.float32)
        return sd, extra
    gguf_sd_loader._qwen_image21_patched = True
    return gguf_sd_loader


def _patch():
    loader = _find_loader()
    if loader is None:
        return False

    # GGUFs tagged `general.architecture = qwen_image21`
    loader.IMG_ARCH_LIST.add(ARCH)

    # GGUFs without architecture metadata (sd.cpp style, e.g. unsloth/leejet) are detected by tensor names.
    # ComfyUI-GGUF imports tools.convert lazily, so import it the same way.
    convert = importlib.import_module(loader.__package__ + ".tools.convert")
    if not any(getattr(a, "arch", None) == ARCH for a in convert.arch_list):
        class ModelQwenImage21(convert.ModelTemplate):
            arch = ARCH
            keys_detect = [("img_in.weight", "txt_in.in_layer.weight", "txt_in.text_norm.weight")]
        convert.arch_list.append(ModelQwenImage21)

    # node modules import gguf_sd_loader by name (nodes.py upstream, nodes/gguf.py in ComfyUI-GGUF-Loader),
    # so rebind it everywhere it was imported
    orig = loader.gguf_sd_loader
    if not getattr(orig, "_qwen_image21_patched", False):
        patched = _make_sd_loader(orig, loader)
        for m in list(sys.modules.values()):
            if isinstance(m, types.ModuleType) and m.__dict__.get("gguf_sd_loader") is orig:
                m.gguf_sd_loader = patched

    logging.info(f"{TAG} ComfyUI-GGUF patched for Qwen-Image-2.1 DiT GGUFs.")
    return True


if not _patch():
    # ComfyUI imports custom nodes in directory-listing order; retry once all nodes are loaded
    from server import PromptServer

    async def _on_startup(app):
        if not _patch():
            logging.warning(f"{TAG} ComfyUI-GGUF not found; this add-on does nothing.")

    PromptServer.instance.app.on_startup.append(_on_startup)
