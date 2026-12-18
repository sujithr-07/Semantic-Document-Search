import uuid
import json
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "research_documents"

CHUNKS_FILE = Path("chunks.jsonl")
EMBEDDINGS_FILE = Path("embeddings.npz")

DB_PATH = "qdrant_db"

# Load embedding model
model = SentenceTransformer(MODEL_NAME)

# Connect to local Qdrant database
client = QdrantClient(path=DB_PATH)


def load_chunks():
    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def load_vectors():
    import numpy as np

    data = np.load(EMBEDDINGS_FILE, allow_pickle=False)
    return data["embeddings"], data["chunk_ids"]


def create_collection():

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        ),
        hnsw_config=models.HnswConfigDiff(
            m=16,
            ef_construct=100
        )
    )

    # Create indexes for metadata filtering
    for field in [
        "file_type",
        "filename",
        "document_id",
        "section"
    ]:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD
            if field != "section"
            else models.PayloadSchemaType.INTEGER
        )

    print("Qdrant collection created successfully.")


def store_vectors():

    chunks = load_chunks()
    vectors, chunk_ids = load_vectors()

    if len(chunks) != len(vectors):
        raise ValueError("Chunk and vector counts do not match.")

    if len(chunks) != len(chunk_ids):
        raise ValueError("Chunk ID and vector counts do not match.")

    if any(
        chunk["chunk_id"] != str(vector_id)
        for chunk, vector_id in zip(chunks, chunk_ids)
    ):
        raise ValueError("Chunk and embedding ID order mismatch.")

    create_collection()

    points = []

    for chunk, vector in zip(chunks, vectors):

        points.append(
            models.PointStruct(
                id=str(uuid.uuid5(
                        uuid.NAMESPACE_DNS,
                        chunk["chunk_id"]
                )),
                vector=vector.tolist(),
                payload={
                    "text": chunk["text"],
                    "source": chunk["filename"],
                    "document_id": chunk["document_id"],
                    "file_type": chunk["file_type"],
                    "page": chunk["section"],
                    "chunk_index": chunk["chunk_index"]
                }
            )
        )

    client.upload_points(
        collection_name=COLLECTION_NAME,
        points=points,
        batch_size=100
    )

    print(f"Successfully stored {len(points)} vectors.")


def search(query, top_k=3, filters=None):

    query_vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    query_filter = None

    if filters:

        conditions = []

        for field, value in filters.items():

            if isinstance(value, list):
                conditions.append(
                    models.FieldCondition(
                        key=field,
                        match=models.MatchAny(any=value)
                    )
                )
            else:
                conditions.append(
                    models.FieldCondition(
                        key=field,
                        match=models.MatchValue(value=value)
                    )
                )

        query_filter = models.Filter(must=conditions)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    ).points

    print(f"\nQuery: {query}")
    print("-" * 70)

    for rank, result in enumerate(results, start=1):

        payload = result.payload

        print(f"\nRank: {rank}")
        print(f"Source: {payload['source']}")
        print(f"Page: {payload['page']}")
        print(f"Score: {result.score:.4f}")
        print(f"Snippet: {payload['text'][:300]}...")

    if not results:
        print("No matching documents found.")

    return results


if __name__ == "__main__":

    store_vectors()

    # Normal semantic search
    search(
        query="What are the applications of machine learning?",
        top_k=3
    )

    # Metadata-filtered search
    search(
        query="What are the applications of machine learning?",
        top_k=3,
        filters={"file_type": "PDF"}
    )
