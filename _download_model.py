"""Pre-download the embedding model with XET disabled (enterprise CA fix)."""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"   # force classic HTTPS, no CAS XET protocol

import sys
sys.path.insert(0, os.path.dirname(__file__))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import truststore
truststore.inject_into_ssl()

MODEL = "paraphrase-multilingual-mpnet-base-v2"
print(f"Downloading {MODEL} via classic HTTPS (XET disabled)...")
print("This is ~970 MB; progress bar below.")

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(MODEL)
# Quick smoke-test encode to confirm weights loaded correctly
vec = model.encode(["test"], normalize_embeddings=True)
print(f"\nModel loaded OK. Embedding dim: {vec.shape[1]}")
print("Download complete — safe to run _live_run.py now.")
