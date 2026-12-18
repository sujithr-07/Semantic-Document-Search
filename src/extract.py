
import fitz
import logging
from pathlib import Path
from docx import Document

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def extract_text(path):
    """
    Extract text from PDF, DOCX and TXT files.

    Returns:
        List of dictionaries:
        [
            {
                "section": 1,
                "text": "Extracted text..."
            }
        ]
    """

    path = Path(path)

    if not path.exists():
        logger.error("File not found: %s", path)
        return []

    if path.stat().st_size == 0:
        logger.warning("Empty file skipped: %s", path)
        return []

    extension = path.suffix.lower()

    try:

        # PDF extraction
        if extension == ".pdf":

            pages = []

            with fitz.open(path) as pdf:

                if pdf.is_encrypted:
                    if not pdf.authenticate(""):
                        logger.warning(
                            "Password-protected PDF skipped: %s",
                            path.name
                        )
                        return []

                for page_number, page in enumerate(pdf, start=1):

                    text = page.get_text("text").strip()

                    pages.append({
                        "section": page_number,
                        "text": text
                    })

                total_chars = sum(
                    len(page["text"]) for page in pages
                )

                # Detect PDFs with no usable text layer
                if total_chars == 0:
                    logger.warning(
                        "Scanned PDF or PDF without text skipped: %s",
                        path.name
                    )
                    return []

                return pages

        # Word document extraction
        elif extension == ".docx":

            document = Document(path)

            paragraphs = [
                paragraph.text.strip()
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            ]

            text = "\n".join(paragraphs)

            if not text:
                logger.warning(
                    "Empty DOCX document: %s",
                    path.name
                )
                return []

            return [{
                "section": 1,
                "text": text
            }]

        # TXT extraction
        elif extension == ".txt":

            text = None

            for encoding in ("utf-8", "utf-8-sig", "cp1252"):

                try:
                    text = path.read_text(encoding=encoding)
                    break

                except UnicodeDecodeError:
                    continue

            if text is None:
                logger.error(
                    "Unable to decode text file: %s",
                    path.name
                )
                return []

            text = text.strip()

            if not text:
                logger.warning(
                    "Empty text file: %s",
                    path.name
                )
                return []

            return [{
                "section": 1,
                "text": text
            }]

        else:
            logger.warning(
                "Unsupported file format: %s",
                path.name
            )
            return []

    except Exception as error:
        logger.error(
            "Extraction failed for %s: %s",
            path.name,
            error
        )
        return []
