"""
Compute MCLP (Mean Continuation Log-Probability) score.

This script computes the MCLP score between generated audio and ground-truth audio,
measuring stylistic consistency as described in the paper.

Usage:
  python compute_contination_score.py \
      --model-path ./MCLP-CS \
      --audio-dir ./outputs/roleplay_tts \
      --gt-jsonl ../WenetSpeech-RP/eval/eval_w_history.jsonl \
      --gt-dir ../WenetSpeech-RP/eval/audio
"""

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch


REPO_ROOT = Path(__file__).resolve().parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rhythm_scoring_model import RhythmScoringModel  # noqa: E402
from s3tokenizer_model import Model as S3TokenizerModel  # noqa: E402


def load_s3tokenizer_model(device: str, download_root: Optional[Path]):
    if download_root is not None:
        return S3TokenizerModel(device=device, path=str(download_root))
    return S3TokenizerModel(device=device)


@dataclass
class Sample:
    name: str
    gt_path: Path
    eval_path: Path
    transcription: str


def extract_transcription_from_prompt(prompt: str) -> str:
    if not prompt:
        return ""
    patterns = [
        r'说[:：]?\s*[“"\'《](.+?)[”"\'》]',
        r'[“"\'《](.+?)[”"\'》]',
    ]
    for pat in patterns:
        m = re.search(pat, prompt)
        if m:
            return m.group(1).strip()
    return prompt.strip()


def load_samples(jsonl_path: Path, eval_dir: Path, gt_dir: Path) -> List[Sample]:
    samples: List[Sample] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            convo = json.loads(line)
            audio_idx = None
            for i in range(len(convo) - 1, -1, -1):
                if "audio_output_path" in convo[i] and "audio_output_reference" in convo[i]:
                    audio_idx = i
                    break
            if audio_idx is None:
                continue
            audio_item = convo[audio_idx]
            name = Path(audio_item["audio_output_path"]).name
            eval_path = eval_dir / name

            gt_path = gt_dir / name
            if not gt_path.exists():
                gt_path = Path(audio_item["audio_output_reference"]).expanduser()

            transcription = ""
            for j in range(audio_idx - 1, -1, -1):
                if convo[j].get("role") in {"user", "human"}:
                    transcription = extract_transcription_from_prompt(convo[j].get("text", ""))
                    break

            samples.append(Sample(name=name, gt_path=gt_path, eval_path=eval_path, transcription=transcription))
    return samples


def build_tts_interleave_data(
    text_tokens: List[int],
    tokens_vq: List[int],
    vq_offset: int,
    tts_start_id: int,
    tts_end_id: int,
    tts_pad_id: int,
    chunk: int = 4,
) -> List[int]:
    tokens_vq = [int(x) + vq_offset for x in tokens_vq]
    chunk_nums = max(math.ceil(len(tokens_vq) / chunk), len(text_tokens))
    text_tokens_tts = text_tokens + [tts_pad_id] * (chunk_nums - len(text_tokens))
    speech: List[int] = []
    for idx in range(chunk_nums):
        speech.extend(text_tokens_tts[idx : idx + 1])
        speech.extend(tokens_vq[idx * chunk : (idx + 1) * chunk])
    return [tts_start_id] + speech + [tts_end_id]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute MCLP (Continuation Score).")
    parser.add_argument(
        "--audio-dir",
        required=True,
        help="Directory containing generated wav files.",
    )
    parser.add_argument(
        "--gt-jsonl",
        required=True,
        help="JSONL with reference audio paths and generated filenames.",
    )
    parser.add_argument(
        "--gt-dir",
        required=True,
        help="Directory containing ground-truth wav files.",
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Local MCLP-CS model path.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for model and tokenizer.",
    )
    parser.add_argument(
        "--s3tokenizer-path",
        default="",
        help="Local directory containing speech_tokenizer_v2_25hz.onnx. "
        "If empty, uses <model-path>/token2wav.",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=4,
        help="VQ chunk size for interleave.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of samples (0 means no limit).",
    )
    parser.add_argument(
        "--save-json",
        default="mclp_results.json",
        help="Path to write detailed outputs.",
    )
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)
    gt_dir = Path(args.gt_dir)
    samples = load_samples(Path(args.gt_jsonl), audio_dir, gt_dir)

    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    if not samples:
        print("No samples found.")
        return

    device = args.device
    print(f"Using device: {device}")

    print("Loading MCLP model...")
    cs_model = RhythmScoringModel(model_path=args.model_path, device=device)

    print("Loading s3tokenizer for wav2token...")
    s3tokenizer_path = Path(args.s3tokenizer_path) if args.s3tokenizer_path else Path(args.model_path) / "token2wav"
    wav2token = load_s3tokenizer_model(device=device, download_root=s3tokenizer_path)

    tokenizer = cs_model.llm_tokenizer
    vq_offset = cs_model.VQ_TOKEN_OFFSET
    tts_start_id = tokenizer.encode("<tts_start>")[0]
    tts_end_id = tokenizer.encode("<tts_end>")[0]
    tts_pad_id = tokenizer.encode("<tts_pad>")[0]

    results: List[Dict] = []
    for idx, sample in enumerate(samples, 1):
        if not sample.eval_path.exists():
            print(f"[skip] eval audio missing: {sample.eval_path}")
            continue
        if not sample.gt_path.exists():
            print(f"[skip] gt audio missing: {sample.gt_path}")
            continue
        if not sample.transcription:
            print(f"[skip] transcription missing: {sample.name}")
            continue

        try:
            gt_tokens_vq = wav2token.extract(str(sample.gt_path))
            eval_tokens_vq = wav2token.extract(str(sample.eval_path))
        except Exception as e:
            print(f"[skip] wav2token failed for {sample.name}: {e}")
            continue

        if gt_tokens_vq is None or eval_tokens_vq is None:
            print(f"[skip] empty VQ tokens for {sample.name}")
            continue

        text_tokens = tokenizer.encode(sample.transcription)
        gt_tokens = build_tts_interleave_data(
            text_tokens,
            gt_tokens_vq.tolist(),
            vq_offset,
            tts_start_id,
            tts_end_id,
            tts_pad_id,
            chunk=args.chunk,
        )
        eval_tokens = build_tts_interleave_data(
            text_tokens,
            eval_tokens_vq.tolist(),
            vq_offset,
            tts_start_id,
            tts_end_id,
            tts_pad_id,
            chunk=args.chunk,
        )

        with torch.no_grad():
            score = cs_model.score(
                eval_interleave_tokens=eval_tokens,
                gt_interleave_tokens=gt_tokens,
                transcription=sample.transcription,
            )

        print(f"[{idx}/{len(samples)}] {sample.name}: MCLP={score['avg_log_prob']:.4f}")
        results.append(
            {
                "file": sample.name,
                "transcription": sample.transcription,
                "score": score,
            }
        )

    if not results:
        print("No results computed.")
        return

    avg_log_prob = sum(r["score"]["avg_log_prob"] for r in results) / len(results)
    avg_prob = sum(r["score"]["avg_prob"] for r in results) / len(results)
    avg_rank = sum(r["score"]["avg_rank"] for r in results) / len(results)

    print(f"\nEvaluated {len(results)} files")
    print(f"MCLP (Mean avg_log_prob): {avg_log_prob:.6f}")
    print(f"Mean avg_prob: {avg_prob:.6f}")
    print(f"Mean avg_rank: {avg_rank:.6f}")

    out_path = Path(args.save_json)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved per-file details to {out_path}")


if __name__ == "__main__":
    main()
