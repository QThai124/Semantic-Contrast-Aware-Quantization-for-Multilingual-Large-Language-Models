"""Xáo nhãn khi hiệu chuẩn: viết câu mẫu cho thuật toán nén và chấm câu trả lời của mô hình."""
from .cau_mau import KINDS, POOLS, calibration, question
from .cham import compare, stray, summary, wrong_letter

__all__ = ["KINDS", "POOLS", "calibration", "question", "compare", "stray", "summary", "wrong_letter"]
