"""Paths and tunables, resolved relative to the repository root.

The generation model path is read from `metadata.json` rather than duplicated
here, so the app and the ADTC profiler can never disagree about which GGUF is
the submission.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METADATA = REPO_ROOT / "metadata.json"

# The 36 MB CLS-pooled encoder fetched by download_embedding_model.sh. Separate
# from the submitted model on purpose: `download_model.sh` must fetch exactly
# the one weight file the profiler scores, and nothing else.
EMBED_MODEL = REPO_ROOT / "model" / "bge-small-en-v1.5-q8_0.gguf"

# Index location. Kept out of the repo — it is derived data, and it contains
# fragments of the user's documents.
INDEX_DIR = REPO_ROOT / ".doculo"

# Where the web UI puts uploaded files. Deliberately not sample_docs/: those are
# committed fixtures, and a user's own contracts must not land in the repository
# or show up in git status.
UPLOAD_DIR = REPO_ROOT / "documents"
VECTORS_FILE = INDEX_DIR / "vectors.npy"
CHUNKS_FILE = INDEX_DIR / "chunks.json"
DOCS_FILE = INDEX_DIR / "docs.json"

# Chunking. ~1000 characters lands around 250 tokens, comfortably inside
# bge-small's 512-token window while staying specific enough that a retrieved
# chunk is about one thing.
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150

# Retrieval depth, re-tuned when the corpus grew from 7 documents to 10. At 7 docs
# k=5 scored 10/10 on the internal QA set and k=4 scored 9/10; at 10 docs that
# reverses — k=4 gives 10/10, k=5 and k=6 give 9/10. The extra passage that helped
# a sparse corpus becomes a distractor once there is more to retrieve. Worth
# re-checking with this sweep whenever the corpus changes materially.
TOP_K = 4
CONTEXT_CTX_SIZE = 4096
MAX_ANSWER_TOKENS = 320

# Below this cosine similarity the corpus is treated as having no answer, and
# the model is never called. Small models will confabulate a plausible payment
# term from an unrelated chunk if you let them see one; refusing early is both
# faster and more honest. Calibrated on the sample corpus.
MIN_SIMILARITY = 0.45

# A relative-score cutoff (drop passages far below the best match) was tried and
# removed. It looked well-motivated — one case answers at k<=2 and refuses at
# k>=3 — but swept across the QA set it only ever traded one failure for another,
# never beating the plain top-k it replaced. Kept here as a note so it does not
# get reinvented.

NOT_FOUND = "Not found in the provided documents."


def model_path() -> Path:
    """Absolute path to the submitted GGUF, per metadata.json `_runtime`."""
    meta = json.loads(METADATA.read_text())
    rel = (meta.get("_runtime") or {}).get("model_path")
    if not rel:
        raise RuntimeError(f"_runtime.model_path missing from {METADATA}")
    return REPO_ROOT / rel


def model_name() -> str:
    meta = json.loads(METADATA.read_text())
    return (meta.get("model") or {}).get("name", "unknown")
