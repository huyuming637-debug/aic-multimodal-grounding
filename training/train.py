"""Train the direct grounding adapter or continue it with the multi-task mix."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("direct", "full"), required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--swift", default="swift")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--execute", action="store_true", help="Start training. By default print the command.")
    args = parser.parse_args()
    if (args.stage == "full") != bool(args.adapter):
        parser.error("Only the full stage requires --adapter pointing to the completed direct checkpoint")
    folders = {"base": args.base.resolve(), "out": args.out.resolve(),
               "adapter": args.adapter.resolve() if args.adapter else ""}
    folders["train"] = args.data.resolve() / f"{args.stage}_train.jsonl"
    folders["val"] = args.data.resolve() / "direct_val.jsonl"
    profiles = json.loads(Path(__file__).with_name("parameters.json").read_text(encoding="utf-8"))
    command = [args.swift, "sft"]
    for option, value in profiles[args.stage].items():
        command.extend((option, value.format_map(folders)))
    print(json.dumps(command, ensure_ascii=False), flush=True)
    if not args.execute:
        return
    cfg = json.loads((folders["base"] / "config.json").read_text(encoding="utf-8"))
    quantization = cfg.get("quantization_config", {})
    if quantization.get("quant_method") != "bitsandbytes" or not quantization.get(
            "load_in_4bit", quantization.get("_load_in_4bit")):
        raise ValueError("Training requires the prequantized four-bit bitsandbytes base")
    if args.adapter:
        adapter = folders["adapter"]
        if not (adapter / "adapter_config.json").is_file() or not any(adapter.glob("adapter_model*.safetensors")):
            raise ValueError("No complete first-stage adapter found")
    files = [folders["train"]] + ([folders["val"]] if args.stage == "direct" else [])
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    if folders["out"].exists() and any(folders["out"].iterdir()):
        raise FileExistsError(f"Choose a new training output directory: {folders['out']}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               TOKENIZERS_PARALLELISM="false", IMAGE_MAX_TOKEN_NUM="1536", VIDEO_MAX_TOKEN_NUM="128",
               WANDB_MODE="disabled", USE_HF="1")
    if args.stage == "full":
        env.pop("AIC_ENABLE_QWEN502_FAST", None)
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
