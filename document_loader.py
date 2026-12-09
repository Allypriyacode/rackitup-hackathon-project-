import logging
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

PDF_DIRECTORY = Path(__file__).parent / "data" / "raw_documents"


def load_pdf_documents(pdf_directory: str | Path = PDF_DIRECTORY) -> list[Document]:
    directory = Path(pdf_directory)
    if not directory.is_dir():
        legacy_directory = directory.with_name("raw__documents")
        if directory == PDF_DIRECTORY and legacy_directory.is_dir():
            logging.warning(
                "PDF folder %s does not exist; using %s instead",
                directory,
                legacy_directory,
            )
            directory = legacy_directory
        else:
            raise FileNotFoundError(f"PDF folder does not exist: {directory}")

    documents: list[Document] = []

    for pdf_path in sorted(directory.iterdir()):
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            continue

        file_documents: list[Document] = []
        try:
            reader = PdfReader(str(pdf_path))
            for page_number, page in enumerate(reader.pages, start=1):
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
            logging.warning("Skipping unreadable PDF %s: %s", pdf_path.name, error)
            continue

        documents.extend(file_documents)

    return documents


if __name__ == "__main__":
    loaded_documents = load_pdf_documents()
    print(f"Loaded {len(loaded_documents)} non-empty PDF pages.")
    for document in loaded_documents:
        print(f"{document.metadata['source']} | page {document.metadata['page']}")