
from pathlib import Path
from collections import Counter

from extract import extract_text


DATA_DIR = Path("data")


def main():

    total_files = 0
    total_pages = 0
    total_characters = 0

    file_types = Counter()

    print("\nDOCUMENT EXTRACTION SUMMARY")
    print("=" * 85)

    print(
        f"{'File':35} "
        f"{'Type':10} "
        f"{'Pages':10} "
        f"{'Characters':12}"
    )

    print("-" * 85)

    for file_path in DATA_DIR.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in (
            ".pdf", ".docx", ".txt"
        ):
            continue

        total_files += 1

        extension = file_path.suffix.lower()
        file_type = extension.upper().replace(".", "")

        extracted = extract_text(file_path)

        pages = len(extracted)

        characters = sum(
            len(section["text"])
            for section in extracted
        )

        file_types[file_type] += 1
        total_pages += pages
        total_characters += characters

        print(
            f"{file_path.name:35} "
            f"{file_type:10} "
            f"{pages:<10} "
            f"{characters:<12}"
        )

    print("-" * 85)

    print(f"Total files: {total_files}")
    print(f"PDF files: {file_types['PDF']}")
    print(f"DOCX files: {file_types['DOCX']}")
    print(f"TXT files: {file_types['TXT']}")
    print(f"Total pages/sections: {total_pages}")
    print(f"Total characters: {total_characters}")


if __name__ == "__main__":
    main()
