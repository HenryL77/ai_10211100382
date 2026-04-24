# ============================================================
# PART B — EMBEDDING PIPELINE
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
#
# Implements:
#   - Sentence-transformer embedding pipeline (manual, no LangChain)
#   - Batch encoding with progress tracking
#   - Embedding normalisation (unit vectors for cosine similarity)
#   - Save / load embeddings to disk (numpy .npy + metadata JSON)
# ============================================================

import os
import json
import logging
import time
from pathlib import Path

import numpy as np

# sentence-transformers: pip install sentence-transformers
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

# ── Model choice ─────────────────────────────────────────────
# all-MiniLM-L6-v2:
#   - 384-dimensional embeddings
#   - Very fast inference (~14k sentences/sec on CPU)
#   - Strong semantic similarity performance on English text
#   - Model size: ~80 MB  (suitable for local / Colab)
#
# Alternatives considered:
#   all-mpnet-base-v2  → better quality, 768-dim, 5× slower
#   multi-qa-MiniLM-L6 → tuned for Q&A retrieval specifically
#   We chose all-MiniLM-L6-v2 as the best speed/quality trade-off
#   for a course project with CPU-only inference.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM       = 384

CHUNKS_DIR  = Path("chunks")
EMBED_DIR   = Path("embeddings")
EMBED_DIR.mkdir(exist_ok=True)


class EmbeddingPipeline:
    """
    Manual embedding pipeline using sentence-transformers.

    Usage:
        pipeline = EmbeddingPipeline()
        pipeline.encode_chunks(chunks, tag="pdf")
        vectors, meta = pipeline.load("pdf")
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        log.info("Loading embedding model: %s", model_name)
        self.model      = SentenceTransformer(model_name)
        self.model_name = model_name
        self.dim        = self.model.get_embedding_dimension()
        log.info("Model loaded  |  embedding dim = %d", self.dim)

    # ── Encode ────────────────────────────────────────────────

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode a list of texts into L2-normalised embedding vectors.

        L2 normalisation converts dot-product similarity into
        cosine similarity, which is more robust to text-length
        variation (longer chunks have larger raw dot products).
        """
        log.info("Encoding %d texts  (batch_size=%d) ...", len(texts), batch_size)
        t0 = time.time()

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # ← L2-normalise
            convert_to_numpy=True,
        )

        elapsed = time.time() - t0
        log.info("Encoded in %.1f s  |  shape: %s", elapsed, vectors.shape)
        return vectors.astype("float32")  # FAISS requires float32

    # ── Encode & save chunks ──────────────────────────────────

    def encode_chunks(self, chunks: list[dict], tag: str) -> np.ndarray:
        """
        Encode a list of chunk dicts and save vectors + metadata.

        Args:
            chunks : output of part_a chunkers
            tag    : "csv" or "pdf"  (used for filenames)

        Saved files:
            embeddings/{tag}_vectors.npy   ← float32 array [N, dim]
            embeddings/{tag}_meta.json     ← chunk metadata (no text)
        """
        texts   = [c["text"] for c in chunks]
        vectors = self.encode(texts)

        # Save vectors
        vec_path = EMBED_DIR / f"{tag}_vectors.npy"
        np.save(vec_path, vectors)
        log.info("Saved vectors → %s  shape=%s", vec_path, vectors.shape)

        # Save metadata (strip heavy text field to keep JSON small)
        meta = []
        for i, c in enumerate(chunks):
            m = {k: v for k, v in c.items() if k != "text"}
            m["embed_index"] = i     # position in the .npy array
            m["text_preview"] = c["text"][:120] + "..."
            m["full_text"]    = c["text"]        # keep for retrieval display
            meta.append(m)

        meta_path = EMBED_DIR / f"{tag}_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        log.info("Saved metadata → %s  (%d entries)", meta_path, len(meta))

        return vectors

    # ── Load ──────────────────────────────────────────────────

    def load(self, tag: str) -> tuple[np.ndarray, list[dict]]:
        """Load previously saved vectors and metadata for a tag."""
        vec_path  = EMBED_DIR / f"{tag}_vectors.npy"
        meta_path = EMBED_DIR / f"{tag}_meta.json"

        if not vec_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"No embeddings found for tag='{tag}'. "
                f"Run encode_chunks() first."
            )

        vectors = np.load(vec_path)
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

        log.info("Loaded %s embeddings: shape=%s", tag, vectors.shape)
        return vectors, meta
