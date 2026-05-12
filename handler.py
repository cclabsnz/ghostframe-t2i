"""
RunPod serverless handler for FLUX.1 [dev] text-to-image generation.

Expected input payload:
{
    "prompt": str,
    "width": int,            # optional, default 768
    "height": int,           # optional, default 1024 (3:4 portrait)
    "steps": int,            # optional, default 25
    "guidance_scale": float, # optional, default 3.5
    "seed": int,             # optional, default -1 (random)
    "output_format": str,    # optional, "png" | "jpg", default "png"
    "lora_path": str,        # optional, HF repo id or local path to character LoRA
    "lora_scale": float,     # optional, default 1.0
}

Returns:
{
    "image_base64": str,
    "mime_type": "image/png",
    "seed_used": int,
    "generation_time_seconds": float,
    "width": int,
    "height": int,
}
"""

import base64
import gc
import io
import os
import random
import time

import runpod
import torch
from PIL import Image

_pipeline = None
_pipeline_key = None


def _get_pipeline(lora_path: str | None = None, lora_scale: float = 1.0):
    global _pipeline, _pipeline_key

    from diffusers import FluxPipeline

    model_id = os.environ.get("FLUX_MODEL_ID", "black-forest-labs/FLUX.1-dev")
    key = f"{model_id}:{lora_path}:{lora_scale}"

    if _pipeline is not None and _pipeline_key == key:
        return _pipeline

    if _pipeline is not None:
        del _pipeline
        gc.collect()
        torch.cuda.empty_cache()

    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        cache_dir=os.environ.get("HF_HOME", "/root/.cache/huggingface"),
    )
    pipe.to("cuda")

    if lora_path:
        pipe.load_lora_weights(lora_path)
        pipe.set_adapters(["default"], adapter_weights=[lora_scale])

    _pipeline = pipe
    _pipeline_key = key
    return pipe


def _run_generation(job_input: dict) -> dict:
    prompt = job_input.get("prompt", "")
    if not prompt:
        raise ValueError("'prompt' is required")

    width         = int(job_input.get("width", 768))
    height        = int(job_input.get("height", 1024))
    steps         = int(job_input.get("steps", 25))
    guidance_scale = float(job_input.get("guidance_scale", 3.5))
    seed          = int(job_input.get("seed", -1))
    output_format = job_input.get("output_format", "png").lower()
    lora_path     = job_input.get("lora_path")
    lora_scale    = float(job_input.get("lora_scale", 1.0))

    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    generator = torch.Generator(device="cuda").manual_seed(seed)
    pipe = _get_pipeline(lora_path=lora_path, lora_scale=lora_scale)

    t0 = time.perf_counter()
    output = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
        output_type="pil",
    )
    elapsed = time.perf_counter() - t0

    image: Image.Image = output.images[0]

    buf = io.BytesIO()
    fmt = "PNG" if output_format == "png" else "JPEG"
    image.save(buf, format=fmt, quality=95)
    image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "image_base64": image_b64,
        "mime_type": f"image/{output_format}",
        "seed_used": seed,
        "generation_time_seconds": round(elapsed, 3),
        "width": width,
        "height": height,
    }


def handler(job: dict) -> dict:
    job_input = job.get("input", {})
    try:
        return _run_generation(job_input)
    except Exception as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
