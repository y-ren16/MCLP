#!/usr/bin/env python3
"""
Multi-GPU role-play speech synthesis with MCLP-RP-TTS-GRPO model.

Design:
  - One process per GPU (spawn), each loads its own model/token2wav pinned to that GPU.
  - Items are split evenly across GPUs; outputs that already exist are skipped.
  - Retries once on CUDA errors and clears cache between retries.

Usage:
  python generate_roleplay_stepaudio2_multigpu.py \
      --model-path ./MCLP-RP-TTS-GRPO \
      --input-jsonl ../WenetSpeech-RP/eval/eval_w_history.jsonl \
      --output-dir ./outputs/roleplay_tts \
      --audio-base ../WenetSpeech-RP/data
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-GPU role-play TTS")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        required=True,
        help="Role-play dialogue file (JSONL, each line is a list of turns)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Local MCLP-RP-TTS-GRPO checkpoint path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./outputs/roleplay_tts"),
        help="Directory to save generated wavs",
    )
    parser.add_argument(
        "--audio-base",
        type=Path,
        default=None,
        help="Base directory for resolving relative audio paths in the input",
    )
    parser.add_argument(
        "--prompt-base",
        type=Path,
        default=None,
        help="Base directory for resolving prompt reference paths",
    )
    parser.add_argument(
        "--prompt-fallback",
        type=Path,
        default=None,
        help="Fallback prompt wav when reference is missing (default: assets/default_male.wav)",
    )
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Maximum new tokens to generate")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for debugging")
    parser.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="Number of GPUs to use (default: all visible GPUs)",
    )
    return parser.parse_args()


def normalize_path(path_str: str, base: Path | None) -> str:
    if not path_str:
        return path_str
    p = Path(path_str)
    if not p.is_absolute() and base is not None:
        p = base / p
    return str(p)


def build_messages(item, audio_base, prompt_base, prompt_fallback):
    messages = [{"role": "system", "content": item[0].get("text", "You are a helpful assistant.")}]
    for turn in item[1:-1]:
        role = turn.get("role", "")
        if role == "user":
            messages.append({"role": "human", "content": turn.get("text", "")})
        elif role == "assistant":
            content_parts = []
            if turn.get("text"):
                content_parts.append({"type": "text", "text": turn["text"]})
            if turn.get("audio_path"):
                audio_path = normalize_path(turn["audio_path"], audio_base)
                content_parts.append({"type": "audio", "audio": audio_path})
            messages.append({"role": "assistant", "content": content_parts if content_parts else None})
        else:
            messages.append({"role": role or "assistant", "content": turn.get("text", "")})

    target = item[-1]
    output_rel = target.get("audio_output_path", f"{target.get('id', 'sample')}.wav")

    # Resolve prompt wav: prefer audio_output_path in prompt_base dir (flat GT audio),
    # fallback to audio_output_reference as relative path, then fallback wav
    prompt_wav = None
    if prompt_base and target.get("audio_output_path"):
        candidate = prompt_base / Path(target["audio_output_path"]).name
        if candidate.exists():
            prompt_wav = str(candidate)
    if not prompt_wav and target.get("audio_output_reference"):
        prompt_wav = normalize_path(target["audio_output_reference"], prompt_base)
        if not Path(prompt_wav).exists():
            prompt_wav = None
    if not prompt_wav:
        prompt_wav = str(prompt_fallback)

    messages.append({"role": "assistant", "content": "<tts_start>", "eot": False})
    return messages, prompt_wav, output_rel


def worker_main(rank, args, items_subset, return_dict):
    torch.cuda.set_device(rank)

    code_dir = Path(__file__).resolve().parent
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    from stepaudio2 import StepAudio2
    from token2wav import Token2wav

    model = StepAudio2(str(args.model_path))
    token2wav = Token2wav(str(args.model_path / "token2wav"))

    prompt_fallback = args.prompt_fallback or (code_dir / "assets" / "default_male.wav")

    ok = skip = fail = 0
    for item in items_subset:
        messages, prompt_wav, output_rel = build_messages(
            item, args.audio_base, args.prompt_base, prompt_fallback
        )
        out_path = args.output_dir / output_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            skip += 1
            continue
        attempts = 0
        while attempts < 2:
            try:
                with torch.inference_mode():
                    _, _, audio_tokens = model(
                        messages,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        do_sample=True,
                    )
                audio_tokens = [x for x in audio_tokens if x < 6561]
                audio_bytes = token2wav(audio_tokens, prompt_wav=prompt_wav)
                with open(out_path, "wb") as f:
                    f.write(audio_bytes)
                ok += 1
                logging.info(f"[GPU {rank}] Generated: {out_path}")
                break
            except torch.cuda.CudaError as cuda_err:
                attempts += 1
                logging.warning(f"[GPU {rank}] CUDA error attempt {attempts}: {cuda_err}")
                torch.cuda.empty_cache()
            except Exception as exc:
                attempts = 2
                logging.exception(f"[GPU {rank}] Failed item: {exc}")
                fail += 1
        else:
            fail += 1

    return_dict[rank] = {"ok": ok, "skip": skip, "fail": fail}


def split_items(items, ngpus):
    buckets = [[] for _ in range(ngpus)]
    for idx, item in enumerate(items):
        buckets[idx % ngpus].append(item)
    return buckets


def main():
    args = parse_args()
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO, datefmt="%H:%M:%S"
    )

    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if args.limit is not None:
        items = items[: args.limit]

    os.makedirs(args.output_dir, exist_ok=True)

    total_gpus = torch.cuda.device_count()
    if total_gpus == 0:
        raise RuntimeError("No CUDA device available.")
    ngpus = args.gpus or total_gpus
    ngpus = min(ngpus, total_gpus)

    logging.info("Loaded %d dialogues; using %d GPUs", len(items), ngpus)

    buckets = split_items(items, ngpus)

    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    for rank in range(ngpus):
        p = mp.Process(target=worker_main, args=(rank, args, buckets[rank], return_dict))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    agg = {"ok": 0, "skip": 0, "fail": 0}
    for stats in return_dict.values():
        for k in agg:
            agg[k] += stats.get(k, 0)

    logging.info("All done. ok=%d skip=%d fail=%d", agg["ok"], agg["skip"], agg["fail"])


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
