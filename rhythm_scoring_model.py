# rhythm_scoring_model.py

import torch
from transformers import AutoTokenizer
import numpy as np
from typing import List, Dict

# 假设本地模块 `stepaudio2` 可用
from stepaudio2_for_cs import StepAudio2_for_CS

class RhythmScoringModel:
    """
    封装了基于预先计算的 token 序列来评估韵律得分的核心逻辑。
    该模型严格遵循用户提供的评分算法。
    """

    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化核心的 StepAudio2 模型和 LLM tokenizer。
        """
        self.device = device
        print("Initializing RhythmScoringModel...")

        # --- 加载模型和 Tokenizer ---
        print(f"Loading StepAudio2 model from: {model_path}")
        self.model = StepAudio2_for_CS(model_path)
        
        print(f"Loading LLM tokenizer from: {model_path}")
        self.llm_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        print("RhythmScoringModel initialized successfully.")

        # --- Token 常量 ---
        self.VQ_TOKEN_OFFSET = self.llm_tokenizer.encode('<audio_0>')[0]

    def _extract_logits(self, eval_interleave_tokens: list, gt_interleave_tokens: list, transcription: str) -> Dict:
        """
        为序列中的每个音频 token 位置提取 logits。
        这是您提供的核心算法。
        """
        audio_token_positions = {i for i, token in enumerate(gt_interleave_tokens) if token >= self.VQ_TOKEN_OFFSET}
        audio_token_logits = {}

        # for i in range(1, len(gt_interleave_tokens)):
        #     if i not in audio_token_positions:
        #         continue

        #     prefix_tokens = gt_interleave_tokens[:i]
            
        #     history = [
        #         {"role": "system", "content": "请合成语音。"},
        #         {"role": "human", "content": [{"type": "text", "text": transcription}]},
        #         {"role": "assistant", "content": [{"type": "text", "text":"<tts_start>"}, {"type":"token", "token": eval_interleave_tokens}], "eot": False},
        #         {"role": "human", "content": [{"type": "text", "text": transcription}]},
        #         {"role": "assistant", "content": [{"type": "token", "token": prefix_tokens}], "eot": False}
        #     ]
            
        #     with torch.no_grad():
        #         logits_tensor = self.model(history, return_logits=True)
            
        #     next_token_logits = logits_tensor[0, -1, :].cpu()
        #     audio_token_logits[i] = next_token_logits
            
        # return audio_token_logits

        history = [
            {"role": "system", "content": "请合成语音。"},
            {"role": "human", "content": [{"type": "text", "text": transcription}]},
            {"role": "assistant", "content": [{"type": "text", "text":"<tts_start>"}, {"type":"token", "token": eval_interleave_tokens}], "eot": False},
            {"role": "human", "content": [{"type": "text", "text": transcription}]},
            {"role": "assistant", "content": [{"type": "token", "token": gt_interleave_tokens}], "eot": False}
        ] 
        with torch.no_grad():
            all_logits = self.model(history, return_logits=True)
        
        model_output_logits = all_logits[0].cpu() # Shape: [L, vocab_size]
        # import pdb; pdb.set_trace()
        audio_token_logits = {}
        for i in audio_token_positions:
            audio_token_logits[i] = model_output_logits[i-1, :]
            
        return audio_token_logits

    def _calculate_metrics(self, logits_dict: dict, gt_interleave_tokens: list) -> Dict:
        """
        为每个 token 计算对数概率、概率和排名。
        这是您提供的核心算法。
        """
        if not logits_dict:
            return None

        log_probs_list, probs_list, ranks_list = [], [], []
        
        for token_idx, logits in logits_dict.items():
            if token_idx >= len(gt_interleave_tokens): continue
            actual_token_id = gt_interleave_tokens[token_idx]
            
            probs = torch.softmax(logits, dim=0)
            log_probs = torch.log_softmax(logits, dim=0)

            token_prob = probs[actual_token_id].item()
            token_log_prob = log_probs[actual_token_id].item()
            
            rank = (probs > token_prob).sum().item() + 1
            
            probs_list.append(token_prob)
            log_probs_list.append(token_log_prob)
            ranks_list.append(rank)

        return {
            "log_probabilities": log_probs_list,
            "probabilities": probs_list,
            "ranks": ranks_list
        }

    def score(self, eval_interleave_tokens: List[int], gt_interleave_tokens: List[int], transcription: str) -> Dict[str, float]:
        """
        运行完整的评估流程并返回最终的平均分数。
        """
        logits_dict = self._extract_logits(eval_interleave_tokens, gt_interleave_tokens, transcription)
        
        metrics = self._calculate_metrics(logits_dict, gt_interleave_tokens)
        
        if not metrics or not metrics.get("log_probabilities"):
            return {"avg_log_prob": 0.0, "avg_prob": 0.0, "avg_rank": 0.0}

        # 计算平均值作为最终输出
        avg_log_prob = np.mean(metrics['log_probabilities'])
        avg_prob = np.mean(metrics['probabilities'])
        avg_rank = np.mean(metrics['ranks'])

        return {
            "avg_log_prob": float(avg_log_prob),
            "avg_prob": float(avg_prob),
            "avg_rank": float(avg_rank)
        }