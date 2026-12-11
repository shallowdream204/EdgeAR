"""Generate one image with a BF16 or EdgeAR packed W8/W4 checkpoint."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from edgear import EdgeART2IPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Local BF16/W8A16/W4A16 checkpoint directory",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/generated.png"))
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampler", choices=["euler", "euler_maruyama"], default="euler"
    )
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        parser.error(f"Model directory does not exist: {args.model_dir}")
    if not torch.cuda.is_available():
        parser.error("An NVIDIA CUDA GPU is required")
    if args.steps < 1 or args.cfg < 1:
        parser.error("--steps must be positive and --cfg must be at least 1")
    torch.set_num_threads(8)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    pipe = EdgeART2IPipeline(
        str(args.model_dir.resolve()), device="cuda", sampler=args.sampler
    )
    if len(pipe.tokenizer.encode(args.prompt)) > 256:
        parser.error("Prompt exceeds the 256-token submission limit")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image = pipe.generate(
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_sampling_steps=args.steps,
        guidance_scale=args.cfg,
        num_images=1,
        seed=args.seed,
    )[0]
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    pixels = np.asarray(image)
    if image.size != (args.width, args.height) or pixels.std() < 1:
        raise RuntimeError("Generated image failed the size/variation check")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    quantization = args.model_dir / "edgear_quantization.json"
    precision = (
        f"W{json.loads(quantization.read_text())['bits']}A16"
        if quantization.exists()
        else "BF16"
    )
    record = {
        "model_dir": str(args.model_dir.resolve()),
        "precision": precision,
        "prompt": args.prompt,
        "seed": args.seed,
        "sampler": args.sampler,
        "resolution": [args.width, args.height],
        "head_steps": args.steps,
        "cfg": args.cfg,
        "gpu": torch.cuda.get_device_name(),
        "generation_seconds": seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "image": str(args.output.resolve()),
        "implementation": str(Path(__file__).resolve().parent),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
