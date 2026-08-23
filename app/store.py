"""A flat cosine-similarity index over chunk embeddings.

Deliberately not FAISS. A single business's paperwork is thousands of chunks,
not millions: at 384 dimensions a brute-force matrix-vector product over 10,000
chunks is ~4 M multiply-adds, microseconds in NumPy and far below the cost of
one generated token. Adding an ANN library would buy nothing measurable and
would add a compiled dependency to a project whose whole premise is running on
whatever laptop the user already owns.

Vectors arrive L2-normalised from llama-embedding, so cosine similarity is a
plain dot product.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config, ingest, llamacpp
from .ingest import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class SyncReport:
    added: list[str]
    changed: list[str]
    removed: list[str]
    unchanged: list[str]
    chunks_embedded: int
    pages_without_text: int

    @property
    def touched(self) -> bool:
        return bool(self.added or self.changed or self.removed)


class Index:
    """Persistent chunk index. Load with `Index.load()`, save with `.save()`."""

    def __init__(
        self,
        vectors: np.ndarray | None = None,
        chunks: list[Chunk] | None = None,
        docs: dict[str, dict] | None = None,
        roots: list[str] | None = None,
        excluded: list[str] | None = None,
    ) -> None:
        self.vectors = (
            vectors
            if vectors is not None
            else np.zeros((0, 0), dtype=np.float32)
        )
        self.chunks = chunks or []
        # Keyed by absolute path, not filename: two folders can each hold an
        # "invoice.pdf", and keying by name would let one silently evict the other.
        self.docs = docs or {}
        # Every folder ever ingested. Without this, syncing folder B would treat
        # folder A's documents as deleted and drop them from the index.
        self.roots = roots or []
        # Paths the user has explicitly retired. Needed because a document that
        # still sits in a watched folder would otherwise be re-indexed by the
        # next sync — "forget this" has to outlive the operation that did it.
        self.excluded = excluded or []

    # ── persistence ──────────────────────────────────────────────────────────

    @classmethod
    def load(cls) -> "Index":
        if not config.CHUNKS_FILE.exists() or not config.VECTORS_FILE.exists():
            return cls()
        vectors = np.load(config.VECTORS_FILE)
        chunks = [ingest.chunk_from_dict(d) for d in json.loads(config.CHUNKS_FILE.read_text())]
        docs, roots, excluded = {}, [], []
        if config.DOCS_FILE.exists():
            raw = json.loads(config.DOCS_FILE.read_text())
            if isinstance(raw, dict) and "docs" in raw:
                docs = raw.get("docs", {})
                roots = raw.get("roots", [])
                excluded = raw.get("excluded", [])
            else:
                # Pre-multi-root index: no roots recorded and keyed by filename.
                # Cheaper to rebuild than to migrate, and the index is disposable.
                return cls()
        if len(chunks) != len(vectors):
            # A half-written index is worse than none: it silently cites the
            # wrong document. Discard and let the caller re-ingest.
            return cls()
        return cls(
            vectors=vectors, chunks=chunks, docs=docs, roots=roots, excluded=excluded
        )

    def save(self) -> None:
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.save(config.VECTORS_FILE, self.vectors)
        config.CHUNKS_FILE.write_text(
            json.dumps([ingest.chunk_to_dict(c) for c in self.chunks], indent=1)
        )
        config.DOCS_FILE.write_text(
            json.dumps(
                {"roots": self.roots, "excluded": self.excluded, "docs": self.docs},
                indent=1,
            )
        )

    # ── mutation ─────────────────────────────────────────────────────────────

    def _drop_doc(self, key: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.source != key]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = (
            self.vectors[keep]
            if self.vectors.size
            else np.zeros((0, 0), dtype=np.float32)
        )
        self.docs.pop(key, None)

    def _matching(self, target: str) -> list[str]:
        """Index keys matching an absolute path or a bare filename."""
        return [
            key
            for key, meta in self.docs.items()
            if target in (key, meta.get("name"), Path(key).name)
        ]

    def forget(self, target: str, *, delete_file: bool = False) -> tuple[list[str], list[str]]:
        """Retire documents from the knowledge base.

        Returns (forgotten, deleted). `delete_file` is honoured only for files
        inside `config.UPLOAD_DIR` — those Doculo put there itself. A document the
        user merely pointed Doculo at belongs to the user, and removing it from
        the index must never remove it from their disk.

        Forgetting records the path so the next sync does not re-index it. When
        the file is deleted there is nothing left to re-index, so no exclusion is
        recorded and re-adding the same file later works normally.
        """
        forgotten, deleted = [], []
        upload_dir = config.UPLOAD_DIR.resolve()
        for key in self._matching(target):
            name = self.docs[key].get("name", Path(key).name)
            self._drop_doc(key)
            path = Path(key)
            owned = path.is_file() and path.resolve().is_relative_to(upload_dir)
            if delete_file and owned:
                path.unlink()
                deleted.append(name)
            else:
                if key not in self.excluded:
                    self.excluded.append(key)
            forgotten.append(name)
        return forgotten, deleted

    def unforget(self, target: str) -> list[str]:
        """Undo `forget`, so the next sync picks the document up again."""
        hits = [k for k in self.excluded if target in (k, Path(k).name)]
        for key in hits:
            self.excluded.remove(key)
        return [Path(k).name for k in hits]

    def _append(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        new = np.asarray(vectors, dtype=np.float32)
        self.vectors = new if not self.vectors.size else np.vstack([self.vectors, new])
        self.chunks.extend(chunks)

    def sync(self, folder: Path, *, embed_model: Path | None = None, verbose: bool = True) -> SyncReport:
        """Bring the index in line with `folder`, re-embedding only what changed."""
        embed_model = embed_model or config.EMBED_MODEL
        if not embed_model.exists():
            raise FileNotFoundError(
                f"embedding model not found at {embed_model}\n"
                f"Run: bash download_embedding_model.sh"
            )

        root = str(folder.resolve())
        if root not in self.roots:
            self.roots.append(root)
        # Drop roots the user has since deleted, so their documents can be
        # retired from the index rather than lingering forever.
        self.roots = [r for r in self.roots if Path(r).is_dir()]

        found: list[Path] = []
        for r in self.roots:
            found.extend(ingest.discover(Path(r)))
        # Drop exclusions whose file is gone: otherwise adding that same path back
        # later would be silently ignored, with nothing on screen to explain why.
        self.excluded = [e for e in self.excluded if Path(e).exists()]
        found = sorted({p.resolve() for p in found} - {Path(e) for e in self.excluded})

        seen = {str(p) for p in found}
        added, changed, unchanged = [], [], []
        removed_keys = [key for key in list(self.docs) if key not in seen]
        removed = [Path(k).name for k in removed_keys]
        for key in removed_keys:
            self._drop_doc(key)

        pending: list[Chunk] = []
        pages_without_text = 0
        for path in found:
            key = str(path)
            known = self.docs.get(key)
            stat = ingest.stat_key(path)

            # Fast path: size and mtime both unchanged, so don't even open it.
            if known and known.get("stat") == stat:
                unchanged.append(path.name)
                continue

            parsed = ingest.chunk_document(path)
            pages_without_text += parsed.pages_without_text
            if parsed.pages_without_text and verbose:
                print(
                    f"  ! {path.name}: {parsed.pages_without_text} page(s) have no "
                    f"text layer (scanned image?) — skipped"
                )

            # Slow path: the file moved but its text may not have. Re-exporting a
            # PDF rewrites its bytes and mtime without changing a word, and
            # re-embedding the corpus for that is pure waste.
            if known and known.get("text_fp") == parsed.text_fingerprint:
                unchanged.append(path.name)
                self.docs[key]["stat"] = stat
                continue

            if known:
                changed.append(path.name)
                self._drop_doc(key)
            else:
                added.append(path.name)

            if not parsed.chunks:
                if verbose:
                    print(f"  ! {path.name}: no extractable text, not indexed")
                continue
            pending.extend(parsed.chunks)
            self.docs[key] = {
                "name": path.name,
                "stat": stat,
                "text_fp": parsed.text_fingerprint,
                "chunks": len(parsed.chunks),
                "pages_without_text": parsed.pages_without_text,
            }

        if pending:
            if verbose:
                print(f"  embedding {len(pending)} chunk(s)…")
            vectors = []
            # Batch to bound peak memory during ingestion: the encoder holds one
            # batch of activations at a time, and a 5,000-chunk folder should not
            # need a 5,000-row buffer before the first save.
            batch = 128
            for i in range(0, len(pending), batch):
                window = pending[i : i + batch]
                vectors.extend(
                    __import__("app.llamacpp", fromlist=["embed"]).embed(
                        [c.text for c in window], embed_model
                    )
                )
            self._append(pending, vectors)

        return SyncReport(
            added=added,
            changed=changed,
            removed=removed,
            unchanged=unchanged,
            chunks_embedded=len(pending),
            pages_without_text=pages_without_text,
        )

    # ── query ────────────────────────────────────────────────────────────────

    def search(self, query_vector: list[float], k: int = config.TOP_K) -> list[Hit]:
        if not self.chunks or not self.vectors.size:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        scores = self.vectors @ q                      # cosine: both sides L2-normalised
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]      # O(n) select, then sort k
        top = top[np.argsort(-scores[top])]
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def summary(self) -> str:
        return f"{len(self.docs)} document(s), {len(self.chunks)} chunk(s)"
