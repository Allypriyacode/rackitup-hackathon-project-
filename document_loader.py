import logging
from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

try:
    from config import PDF_DIRECTORY
except ImportError:
    PDF_DIRECTORY = Path("data")


def load_pdf_documents(
    pdf_directory: str | Path = PDF_DIRECTORY,
) -> list[Document]:
    directory = Path(pdf_directory)
    documents: list[Document] = []

    if not directory.exists():
        logging.warning("Directory does not exist: %s", directory)
        return documents
        for pdf_path in sorted(directory.iterdir()):
            if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
                continue

        file_documents: list[Document] = []
        try:
            reader = PdfReader(str(pdf_path))
            for page_number, page in enumerate(reader.pages):
                text = page.extract_text()
                if text is None or not text.strip():
                    continue
                file_documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_number,
                        },
                    )
                )
        except (OSError, PdfReadError) as error:
            logging.warning("Skipping unreadable PDF %s: %s", pdf_path, error)
            return documents

        documents.extend(file_documents)

    return documents