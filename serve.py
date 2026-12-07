"""Start a local FP8 vLLM service with the competition tokenizer and tool interface."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from submission_io import file_hash, save_json

FULL_ADAPTER = "cfc224eab2026694299537df6cf5b5d6171f7a32b1161a12da2ce2d4e383fbd5"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("old","full"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--identity-dir", type=Path, default=Path("model_identity"))
    p.add_argument("--identity-only", action="store_true")
    p.add_argument("--port", type=int)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    if args.workers < 1 or args.gpus < 1:
        p.error("GPU and sequence counts must be positive.")
    config = json.loads((args.weights / "config.json").read_bytes())
    if config.get("quantization_config", {}).get("quant_method") != "fp8":
        p.error("Expected the FP8 inference checkpoint.")
    template = args.tokenizer / "chat_template.jinja"
    if not template.is_file():
        p.error("Missing tokenizer chat template.")
    if args.role == "full":
        if args.adapter is None:
            p.error("The full branch requires --adapter.")
        if file_hash(args.adapter / "adapter_model.safetensors") != FULL_ADAPTER:
            p.error("Adapter hash differs from the frozen full model.")
    elif args.adapter:
        p.error("The original branch runs on the base model.")
    sizes = sorted({1, args.workers, *(n for n in (2,4,8,16) if n <= args.workers)})
    graph = {"mode":0, "cudagraph_mode":"FULL_DECODE_ONLY", "cudagraph_capture_sizes":sizes,
             "max_cudagraph_capture_size":args.workers}
    command = [sys.executable,"-m","vllm.entrypoints.openai.api_server",
               "--model",str(args.weights),"--tokenizer",str(args.tokenizer),"--chat-template",str(template),
               "--quantization","fp8","--load-format","auto","--dtype","bfloat16",
               "--max-model-len","196608","--reasoning-parser","qwen3",
               "--tool-call-parser","qwen3_xml","--enable-auto-tool-choice",
               "--limit-mm-per-prompt",'{"image":12}',"--mm-processor-kwargs",'{"max_pixels":1572864}',
               "--host","127.0.0.1","--port",str(args.port or (8051 if args.role=="full" else 8068)),
               "--tensor-parallel-size",str(args.gpus),"--max-num-seqs",str(args.workers),
               "--max-num-batched-tokens","8192","--gpu-memory-utilization","0.95",
               "--compilation-config",json.dumps(graph)]
    if args.role=="full":
        command += ["--served-model-name","qwen38-fp8-base","--enable-lora","--lora-modules",
                    "qwen-full-postv32-fp8="+str(args.adapter),"--max-lora-rank","16",
                    "--max-loras","1","--max-cpu-loras","2"]
    else:
        command += ["--kv-cache-dtype","fp8","--served-model-name","qwen3.8-27b-fp8"]
    weights = sorted(p for p in args.weights.iterdir() if p.is_file()
                     and (p.suffix in (".safetensors",".bin",".json") or p.name=="chat_template.jinja"))
    if not any(p.suffix in (".safetensors",".bin") for p in weights):
        p.error("No local weight shards found.")
    tokenizer = sorted(p for p in args.tokenizer.iterdir() if p.is_file()
                       and p.suffix in (".json",".jinja",".model",".tiktoken",".txt",".py"))
    profile = {"name":"qwen-full-postv32-fp8" if args.role=="full" else "qwen3.8-27b-fp8",
               "role":args.role,"backend":"vllm","precision":"fp8",
               "weights":{p.name:file_hash(p) for p in weights},
               "tokenizer":{p.name:file_hash(p) for p in tokenizer},
               "adapter":({n:file_hash(args.adapter/n) for n in ("adapter_model.safetensors","adapter_config.json")}
                          if args.role=="full" else None)}
    save_json(args.identity_dir / (args.role+".json"), profile)
    if not args.identity_only:
        subprocess.run(command, check=True)


if __name__=="__main__":
    main()

