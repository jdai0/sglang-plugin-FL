"""Opt-in Unlimited-OCR ATen routes for the pinned SGLang/MUSA runtime."""


def register():
    from .runtime import register as register_routes

    register_routes()


def register_f3():
    """Install the qualified OCR custom routes after the F2 ATen routes."""
    import os

    if os.getenv("SGLANG_FL_OCR_OP001") == "1":
        from .. import unlimited_ocr_copy_from

        unlimited_ocr_copy_from.register()
    if os.getenv("SGLANG_FL_OCR_OP002") == "1":
        from .. import unlimited_ocr_foreach_copy

        unlimited_ocr_foreach_copy.register()
    if os.getenv("SGLANG_FL_OCR_OP003_006") == "1":
        from .. import unlimited_ocr_aten_003_006

        unlimited_ocr_aten_003_006.register()
