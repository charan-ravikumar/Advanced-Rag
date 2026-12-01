"""The cross-encoder as an ONNX model on onnxruntime (experiment H1). Same callable as ``rag.rerankers.CrossEncoderReranker``.

Importing this module loads nothing. The tokenizer comes from the local HuggingFace cache at the pinned revision; the ONNX file is made by
``scripts/export_reranker_onnx.py``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path


class OnnxCrossEncoderReranker:
    def __init__(self, model_path: Path, model_name: str, revision: str, *, max_length: int = 512, batch_size: int = 16, threads: int = 0):
        self.path = Path(model_path)
        self.name = model_name
        self.revision = revision
        self.max_length = max_length
        self.batch_size = batch_size
        self.threads = threads
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            import onnxruntime as ort
            from transformers import AutoTokenizer

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads  # 0 = onnxruntime's default
            session = ort.InferenceSession(str(self.path), options, providers=["CPUExecutionProvider"])
            tokenizer = AutoTokenizer.from_pretrained(self.name, revision=self.revision, local_files_only=True)
            self._loaded = session, tokenizer
        return self._loaded

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        """Raw logits (higher = better)."""
        if not texts:
            return []
        session, tokenizer = self._load()
        wanted = [i.name for i in session.get_inputs()]
        scores: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            encoded = tokenizer([query] * len(batch), batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="np")
            logits = session.run(None, {name: encoded[name].astype("int64") for name in wanted})[0]
            scores += [float(s) for s in logits.reshape(-1)]
        return scores

    def describe(self) -> dict:
        return {"class": type(self).__name__, "name": self.name, "revision": self.revision, "max_length": self.max_length,
                "batch_size": self.batch_size, "device": "cpu", "threads": self.threads, "file": self.path.name,
                "bytes": self.path.stat().st_size, "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()}
