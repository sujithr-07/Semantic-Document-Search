
import hashlib
import json
from pathlib import Path

import tiktoken


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

ENCODING = tiktoken.get_encoding("cl100k_base")


def create_chunk_id(document_id, section, start_token):

    unique_value = f"{document_id}:{section}:{start_token}"

    return hashlib.sha256(
        unique_value.encode("utf-8")
    ).hexdigest()[:16]


def chunk_text(
    text,
    document_id,
    section=1,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    tokens = ENCODING.encode(text)

    chunks = []

    start = 0
    chunk_index = 0

    while start < len(tokens):

        end = min(start + chunk_size, len(tokens))

        chunk_tokens = tokens[start:end]

        chunk_content = ENCODING.decode(chunk_tokens)

        chunk_id = create_chunk_id(
            document_id,
            section,
            start
        )

        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_content,
            "section": section,
            "chunk_index": chunk_index,
            "start_token": start,
            "end_token": end,
            "token_count": len(chunk_tokens)
        })

        chunk_index += 1

        if end == len(tokens):
            break

        start = end - overlap

    return chunks


def add_metadata(chunks, filename, file_type):

    document_id = Path(filename).stem

    for chunk in chunks:

        chunk["document_id"] = document_id
        chunk["filename"] = filename
        chunk["file_type"] = file_type.upper()

    return chunks


def save_chunks(chunks, output_path="chunks.jsonl"):

    output_path = Path(output_path)

    with output_path.open("w", encoding="utf-8") as file:

        for chunk in chunks:

            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )
