"""Route the qualified OCR shapes to their FlagGems implementations."""

import logging
import os

import torch


from flaggems_sglang.ops.ocr_prefill_batch import sam_crop_projection


LOG = logging.getLogger(__name__)
ACTIVE = set(filter(None, os.getenv("SGLANG_FL_OCR_OPERATOR_BATCH", "").split(",")))
CONV_LAST = os.getenv("SGLANG_FL_OCR_OP020_INPUT_LAST") == "1"
CONV_OUTPUT_LAST = os.getenv("SGLANG_FL_OCR_OP020_OUTPUT_LAST") == "1"
CONV_CONFIG = tuple(map(int, os.getenv("SGLANG_FL_OCR_OP020_CONFIG", "64,64,4").split(",")))
_reported = set()


def report(op):
    if op not in _reported:
        LOG.info("OCR batch FlagGems route OP%s active", op)
        _reported.add(op)


def crop_projection(original, embed, value):
    conv = embed.proj
    layout = torch.channels_last if CONV_LAST else torch.contiguous_format
    if (value.device.type != "musa" or value.dtype != torch.bfloat16
            or value.shape != (16, 3, 640, 640) or not value.is_contiguous(memory_format=layout)
            or conv.weight.shape != (768, 3, 16, 16) or conv.weight.dtype != value.dtype
            or conv.bias is None or conv.bias.dtype != value.dtype
            or conv.stride != (16, 16) or conv.padding != (0, 0) or conv.dilation != (1, 1)
            or conv.groups != 1 or torch.is_grad_enabled()):
        return original(embed, value)
    result = sam_crop_projection(value, conv.weight, conv.bias, CONV_OUTPUT_LAST, *CONV_CONFIG)
    report("020")
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    routes = {
        "020": ("sglang.srt.models.deepseek_ocr.PatchEmbed.forward", crop_projection),
    }
    for op in sorted(ACTIVE):
        target, function = routes[op]
        HookRegistry.register(target, function, HookType.AROUND)

    if os.getenv("SGLANG_FL_OCR_OP039") == "1":
        from .unlimited_ocr_image_spans import register as register_image_spans

        register_image_spans()
