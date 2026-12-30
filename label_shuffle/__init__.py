"""Xáo nhãn khi hiệu chuẩn (label-shuffled calibration) cho lượng tử hóa 2 bit.

Ba mô-đun đầu chỉ cần Python: prompts (viết câu mẫu), scoring (chấm), demo. Mô-đun data cần pyarrow và huggingface_hub.
Hai mô-đun quantization và evaluation cần PyTorch, Transformers, AutoRound và một GPU.
"""
from .prompts import KINDS, POOLS, calibration, mixed_calibration, question, reading_calibration, reading_question
from .scoring import compare, stray, summary, wrong_letter

__all__ = ["KINDS", "POOLS", "calibration", "mixed_calibration", "question", "reading_calibration", "reading_question",
           "compare", "stray", "summary", "wrong_letter"]
