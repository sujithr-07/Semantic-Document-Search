
import hashlib
import json
import logging
import time

from pathlib import Path

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 64
MAX_RETRIES = 3

CHUNKS_FILE = Path("chunks.jsonl")
CACHE_DIR = Path("cache/embeddings")
LOG_DIR = Path("logs")

OUTPUT_FILE = Path("embeddings.npz")

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def get_cache_key(chunk, model_name=MODEL_NAME):
    """
    Generate a cache key based on chunk ID,
    content and embedding model.

    Changed text or model creates a new cache entry.
    """

    content = (
        model_name
        + ":"
        + chunk["chunk_id"]
        + ":"
        + chunk["text"]
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def load_chunks(path=CHUNKS_FILE):
    """
    Read chunks from JSONL.
    """

    chunks = []

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def load_cached_embedding(cache_path, dimension):
    """
    Load an existing valid embedding.
    """

    try:
        if cache_path.exists():

            vector = np.load(cache_path, allow_pickle=False)

            if vector.shape == (dimension,):
                return vector

            logger.warning(
                "Invalid cache vector: %s",
                cache_path.name
            )

    except Exception as error:

        logger.warning(
            "Cache read failed: %s",
            error
        )

    return None


def save_cached_embedding(cache_path, vector):
    """
    Save embedding safely using a temporary file.
    """

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = cache_path.with_name(
        cache_path.stem + ".tmp.npy"
    )

    np.save(temporary_path, vector)

    temporary_path.replace(cache_path)


def embed_corpus():

    start_time = time.perf_counter()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No chunks found in chunks.jsonl")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs found. Fix IDs before embedding."
        )

    print(f"\nTotal chunks: {len(chunks)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Model: {MODEL_NAME}")

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    dimension = model.get_sentence_embedding_dimension()

    # Store vectors in original chunk order.
    vectors = [None] * len(chunks)

    missing = []
    cache_hits = 0

    # Check disk cache
    for index, chunk in enumerate(chunks):

        cache_key = get_cache_key(chunk)
        cache_path = CACHE_DIR / f"{cache_key}.npy"

        cached_vector = load_cached_embedding(
            cache_path,
            dimension
        )

        if cached_vector is not None:

            vectors[index] = cached_vector
            cache_hits += 1

        else:

            missing.append((index, chunk, cache_path))

    print(f"\nCache hits: {cache_hits}")
    print(f"Chunks requiring embedding: {len(missing)}")

    # Embed missing chunks in batches.
    with tqdm(
        total=len(chunks),
        initial=cache_hits,
        desc="Embedding chunks",
        unit="chunk"
    ) as progress:

        for batch_start in range(
            0,
            len(missing),
            BATCH_SIZE
        ):

            batch = missing[
                batch_start:batch_start + BATCH_SIZE
            ]

            texts = [
                item[1]["text"]
                for item in batch
            ]

            success = False

            for attempt in range(1, MAX_RETRIES + 1):

                try:

                    embeddings = model.encode(
                        texts,
                        batch_size=BATCH_SIZE,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )

                    embeddings = np.asarray(
                        embeddings,
                        dtype=np.float32
                    )

                    if embeddings.shape != (
                        len(batch),
                        dimension
                    ):
                        raise ValueError(
                            "Unexpected embedding shape"
                        )

                    # Save each vector separately.
                    for item, vector in zip(batch, embeddings):

                        index, chunk, cache_path = item

                        save_cached_embedding(
                            cache_path,
                            vector
                        )

                        vectors[index] = vector

                    success = True
                    break

                except Exception as error:

                    logger.warning(
                        "Batch failed. Attempt %s/%s: %s",
                        attempt,
                        MAX_RETRIES,
                        error
                    )

                    time.sleep(attempt)

            if not success:

                failed_ids = [
                    item[1]["chunk_id"]
                    for item in batch
                ]

                with open(
                    LOG_DIR / "failed_batches.log",
                    "a",
                    encoding="utf-8"
                ) as log_file:

                    log_file.write(
                        json.dumps({
                            "batch_start": batch_start,
                            "chunk_ids": failed_ids,
                            "error": str(error)
                        }) + "\n"
                    )

                logger.error(
                    "Batch permanently failed: %s",
                    failed_ids
                )

            progress.update(len(batch))

    # Verify results.
    successful_vectors = sum(
        vector is not None for vector in vectors
    )

    failed_vectors = len(chunks) - successful_vectors

    elapsed_time = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("EMBEDDING SUMMARY")
    print("=" * 65)

    print(f"Total chunks: {len(chunks)}")
    print(f"Cache hits: {cache_hits}")
    print(f"New embeddings: {len(missing) - failed_vectors}")
    print(f"Failed embeddings: {failed_vectors}")
    print(f"Vector dimensions: {dimension}")
    print(f"Total time: {elapsed_time:.2f} seconds")

    # Local model: no API inference charge.
    print("Embedding API cost: $0.00 (local inference)")

    if failed_vectors == 0:

        final_embeddings = np.stack(vectors)

        np.savez_compressed(
            OUTPUT_FILE,
            embeddings=final_embeddings,
            chunk_ids=np.array(chunk_ids)
        )

        saved_count = len(
            np.load(OUTPUT_FILE, allow_pickle=False)["embeddings"]
        )

        print(f"Saved vectors: {saved_count}")

        assert saved_count == len(chunks)

        print("Verification: PASSED")
        print(f"Output: {OUTPUT_FILE}")

    else:

        print("Verification: FAILED")
        print("Fix failed batches and rerun the program.")

        raise RuntimeError(
            f"{failed_vectors} chunks do not have embeddings"
        )

    print("=" * 65)


if __name__ == "__main__":
    embed_corpus()
