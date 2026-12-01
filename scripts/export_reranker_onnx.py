"""Export the pinned cross-encoder to ONNX (fp32) and quantize it to int8 (dynamic). Local cache only; writes outside the repository.

    python scripts/export_reranker_onnx.py [--out DIR]     # DIR/reranker_fp32.onnx and DIR/reranker_int8.onnx

Needs the ``onnx`` extra.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DEFAULT_OUT = Path.home() / ".local" / "share" / "advrag" / "reranker_onnx"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def export(out: Path, model_name: str, revision: str) -> tuple[Path, Path]:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision, local_files_only=True,
                                                               attn_implementation="eager").eval()

    class Logits(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits

    out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out / "reranker_fp32.onnx", out / "reranker_int8.onnx"
    example = tokenizer(["a question", "another"], ["a passage", "a longer passage of text"], padding=True, return_tensors="pt")
    torch.onnx.export(Logits(model), tuple(example[n] for n in INPUTS), str(fp32), input_names=list(INPUTS), output_names=["logits"],
                      dynamic_axes={**{n: {0: "batch", 1: "tokens"} for n in INPUTS}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    return fp32, int8


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    from config import cfg

    for path in export(Path(args.out), cfg.pipeline.reranker_model, cfg.pipeline.reranker_revision):
        print(f"{path}  {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
