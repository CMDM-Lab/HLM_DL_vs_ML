#!/usr/bin/env python
"""
Prepare the pretrained ChemBERTa checkpoint as a self-contained local directory.

Two problems make this necessary:

  1. DeepChem/ChemBERTa-77M-MTR ships only `pytorch_model.bin`, and transformers 5.x
     refuses to load the legacy pickle format - it requires safetensors.
  2. The GCP VM should not depend on reaching huggingface.co mid-run. Converting
     once and uploading the directory to the bucket makes the benchmark
     reproducible and removes a network failure mode from a billing machine.

Run once locally, then upload data/chemberta/ to the bucket alongside the data.

Usage:  python prepare_chemberta.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import socksio  # noqa: F401  - registers SOCKS support for huggingface_hub's httpx client
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

REPO = "DeepChem/ChemBERTa-77M-MTR"
OUT = Path("/Users/wangpeihua/Documents/HLM Claude Science/data/chemberta")
PLAIN = ["config.json", "merges.txt", "vocab.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in PLAIN:
        try:
            shutil.copy(hf_hub_download(REPO, name), OUT / name)
            print(f"  copied  {name}")
        except Exception as e:
            print(f"  skipped {name} ({type(e).__name__})")

    bin_path = hf_hub_download(REPO, "pytorch_model.bin")
    state = torch.load(bin_path, map_location="cpu", weights_only=True)
    # safetensors rejects shared storage; clone every tensor so each owns its buffer
    state = {k: v.clone().contiguous() for k, v in state.items()
             if isinstance(v, torch.Tensor)}
    save_file(state, OUT / "model.safetensors", metadata={"format": "pt"})
    print(f"  converted pytorch_model.bin -> model.safetensors "
          f"({sum(v.numel() for v in state.values()):,} parameters)")

    # verify it loads back through the normal transformers path
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(OUT)
    mod = AutoModelForSequenceClassification.from_pretrained(
        OUT, num_labels=1, problem_type="regression", ignore_mismatched_sizes=True)
    n = sum(p.numel() for p in mod.parameters())
    print(f"\n[verified] loads from {OUT}")
    print(f"           {n:,} parameters, vocab {tok.vocab_size}, "
          f"hidden {mod.config.hidden_size}, layers {mod.config.num_hidden_layers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
