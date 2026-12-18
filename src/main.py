
from pathlib import Path
from collections import defaultdict

from src.extract import extract_text
from src.chunk import (
    chunk_text,
    add_metadata,
    save_chunks,
    ENCODING,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


DATA_DIR = Path("data")
OUTPUT_FILE = "chunks.jsonl"


def process_documents():

    all_chunks = []
    document_stats = defaultdict(int)

    for file_path in sorted(DATA_DIR.rglob("*")):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in (
            ".pdf", ".docx", ".txt"
        ):
            continue

        print(f"Processing: {file_path.name}")

        extracted_sections = extract_text(file_path)

        if not extracted_sections:
            continue

        file_type = file_path.suffix.upper().replace(".", "")

        document_id = file_path.stem

        document_chunks = []

        for section_data in extracted_sections:

            text = section_data["text"]
            section = section_data["section"]

            chunks = chunk_text(
                text=text,
                document_id=document_id,
                section=section
            )

            chunks = add_metadata(
                chunks,
                file_path.name,
                file_type
            )

            document_chunks.extend(chunks)

        all_chunks.extend(document_chunks)

        document_stats[file_path.name] = len(document_chunks)

        print(
            f"  Sections: {len(extracted_sections)} | "
            f"Chunks: {len(document_chunks)}"
        )

    save_chunks(all_chunks, OUTPUT_FILE)

    print_statistics(all_chunks, document_stats)


def print_statistics(chunks, document_stats):

    print("\n" + "=" * 70)
    print("DOCUMENT CHUNKING STATISTICS")
    print("=" * 70)

    for filename, count in document_stats.items():

        print(f"{filename:35} {count} chunks")

    if not chunks:
        print("\nNo chunks generated.")
        return

    token_counts = [
        chunk["token_count"]
        for chunk in chunks
    ]

    average_tokens = sum(token_counts) / len(token_counts)

    print("-" * 70)

    print(f"Total documents processed: {len(document_stats)}")
    print(f"Total chunks: {len(chunks)}")

    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    print(f"Average tokens per chunk: {average_tokens:.2f}")
    print(f"Smallest chunk: {min(token_counts)} tokens")
    print(f"Largest chunk: {max(token_counts)} tokens")

    print(f"Output file: {OUTPUT_FILE}")

    print("=" * 70)


if __name__ == "__main__":
    process_documents()
