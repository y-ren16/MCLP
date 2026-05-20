# MCLP-TTS: Evaluating and Rewarding LALMs for Expressive Role-Play TTS

This repository contains the inference code and model weights for the paper:

> **Evaluating and Rewarding LALMs for Expressive Role-Play TTS via Mean Continuation Log-Probability**
> Yong Ren\*, Jingbei Li\*, Haiyang Sun, Yujie Chen, Cheng Yi, Yechang Huang, Hao Gu, Ye Bai, Xuerui Yang
> ICML 2026 | [Paper](https://arxiv.org/abs/2601.22661)

<p align="center">
📑 <a href="https://arxiv.org/abs/2601.22661">Paper</a> &nbsp;|&nbsp;
🎧 <a href="https://mclp-tts.github.io/mclp/">Demo</a> &nbsp;|&nbsp;
📊 <a href="https://huggingface.co/datasets/y-ren16/WenetSpeech-RP">Dataset</a> &nbsp;|&nbsp;
🗣️ <a href="https://huggingface.co/y-ren16/MCLP-RPTTS">MCLP-RPTTS Model</a> &nbsp;|&nbsp;
🔢 <a href="https://huggingface.co/y-ren16/MCLP-Score">MCLP-Score Model</a>
</p>

## Overview

We provide:
- **[MCLP-RPTTS](https://huggingface.co/y-ren16/MCLP-RPTTS)**: The Role-Play TTS model fine-tuned with SFT + GRPO using MCLP reward
- **[MCLP-Score](https://huggingface.co/y-ren16/MCLP-Score)**: The Continuation Score model for computing MCLP metric
- **[WenetSpeech-RP](https://huggingface.co/datasets/y-ren16/WenetSpeech-RP)**: A large-scale Role-Play TTS dataset with rich scene and character annotations
- **Inference code**: Scripts for role-play speech synthesis and MCLP evaluation

## Directory Structure

```
Release/
├── MCLP-TTS/                         # Inference code
│   ├── generate_roleplay_stepaudio2_multigpu.py   # Role-play TTS inference
│   ├── compute_contination_score.py               # MCLP score computation
│   ├── stepaudio2.py                 # StepAudio2 model wrapper (for TTS)
│   ├── stepaudio2_for_cs.py          # StepAudio2 model wrapper (for CS)
│   ├── rhythm_scoring_model.py       # MCLP scoring logic
│   ├── s3tokenizer_model.py          # Audio tokenizer wrapper
│   ├── token2wav.py                  # Token-to-waveform vocoder
│   ├── utils.py                      # Audio utilities
│   ├── cosyvoice2/                   # Flow-matching model definitions
│   ├── flashcosyvoice/               # Flow-matching vocoder modules
│   └── assets/                       # Default prompt wavs
├── MCLP-RP-TTS-GRPO/                # Role-Play TTS model weights (~17GB)
│   ├── model-*.safetensors           # Model shards
│   ├── config.json                   # Model config
│   ├── tokenizer.json                # Tokenizer
│   └── token2wav/                    # Vocoder weights
└── MCLP-CS/                          # MCLP Continuation Score model weights (~17GB)
    ├── model-*.safetensors           # Model shards
    ├── config.json                   # Model config
    ├── tokenizer.json                # Tokenizer
    └── token2wav/                    # Audio tokenizer (s3tokenizer)
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.3 with CUDA
- GPU: at least 1x A100/H100 (80GB) for inference

```bash
pip install transformers==4.49.0 torchaudio librosa onnxruntime s3tokenizer diffusers hyperpyyaml numpy
```

## Usage

### 0. Extract Test Audio from Parquet (for W. History mode)

The `eval_w_history.jsonl` format includes audio history from the test set. You need to extract audio from `test_audio.parquet`:

```python
import pyarrow.parquet as pq
from pathlib import Path

table = pq.read_table("path/to/WenetSpeech-RP/data/test_audio.parquet")
output_dir = Path("./extracted_audio")

STRIP_PREFIX = "/data/Code/MCLP/RP-TTS-Data/OpenSource/testset_enhanced_wavs/"
for i in range(table.num_rows):
    audio = table.column("audio")[i].as_py()
    rel_path = audio["path"]
    if rel_path.startswith(STRIP_PREFIX):
        rel_path = rel_path[len(STRIP_PREFIX):]
    out_path = output_dir / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio["bytes"])
```

### 1. Role-Play TTS Inference

Generate expressive role-play speech from the evaluation set:

```bash
cd MCLP-TTS

# With audio history (requires audio files for dialogue context)
python generate_roleplay_stepaudio2_multigpu.py \
    --model-path ../MCLP-RP-TTS-GRPO \
    --input-jsonl /path/to/WenetSpeech-RP/eval/eval_w_history.jsonl \
    --output-dir ./outputs/roleplay_tts \
    --audio-base /path/to/extracted_test_audio \
    --prompt-base /path/to/WenetSpeech-RP/eval/audio \
    --gpus 1

# Without audio history (cold-start, no audio context needed)
python generate_roleplay_stepaudio2_multigpu.py \
    --model-path ../MCLP-RP-TTS-GRPO \
    --input-jsonl /path/to/WenetSpeech-RP/eval/eval_wo_history.jsonl \
    --output-dir ./outputs/roleplay_tts_wo_history \
    --prompt-base /path/to/WenetSpeech-RP/eval/audio \
    --gpus 1
```

**Arguments:**
| Argument | Description |
|----------|-------------|
| `--model-path` | Path to MCLP-RP-TTS-GRPO checkpoint |
| `--input-jsonl` | Input dialogue file (eval_w_history.jsonl or eval_wo_history.jsonl) |
| `--output-dir` | Directory to save generated wav files |
| `--audio-base` | Base directory for resolving audio history paths (for w_history mode; audio can be extracted from test_audio.parquet) |
| `--prompt-base` | Base directory for prompt/reference wavs (GT audio directory) |
| `--gpus` | Number of GPUs to use (default: all available) |
| `--temperature` | Sampling temperature (default: 0.7) |
| `--limit` | Limit number of samples for debugging |

### 2. Compute MCLP Score

Evaluate the generated audio against ground-truth using the MCLP metric:

```bash
cd MCLP-TTS

python compute_contination_score.py \
    --model-path ../MCLP-CS \
    --audio-dir ./outputs/roleplay_tts \
    --gt-jsonl /path/to/WenetSpeech-RP/eval/eval_w_history.jsonl \
    --gt-dir /path/to/WenetSpeech-RP/eval/audio \
    --save-json mclp_results.json
```

**Arguments:**
| Argument | Description |
|----------|-------------|
| `--model-path` | Path to MCLP-CS checkpoint |
| `--audio-dir` | Directory containing generated wav files |
| `--gt-jsonl` | JSONL file with ground-truth references |
| `--gt-dir` | Directory containing ground-truth wav files |
| `--save-json` | Output path for per-file results |

**Output:**
```
MCLP (Mean avg_log_prob): -4.636xxx
Mean avg_prob: 0.xxxxx
Mean avg_rank: xx.xx
```

The MCLP score (avg_log_prob) is the primary metric. Higher values indicate better stylistic consistency with the ground-truth.

## Citation

```bibtex
@inproceedings{ren2026mclp,
  title={Evaluating and Rewarding LALMs for Expressive Role-Play TTS via Mean Continuation Log-Probability},
  author={Ren, Yong and Li, Jingbei and Sun, Haiyang and Chen, Yujie and Yi, Cheng and Huang, Yechang and Gu, Hao and Bai, Ye and Yang, Xuerui},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026}
}
```

## License

The code is released under [Apache 2.0](LICENSE). The model weights are released under [Apache 2.0](LICENSE).

## Acknowledgements

This project builds upon:
- [Step-Audio 2](https://github.com/stepfun-ai/Step-Audio2)
- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice)
- [FlashCosyVoice](https://github.com/xingchensong/FlashCosyVoice)
