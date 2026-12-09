import os
from collections.abc import Iterable

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from document_loader import load_pdf_documents
from text_splitter import split_documents

CHROMA_DB_DIRECTORY = "chroma_db"


def get_embeddings() -> OpenAIEmbeddings:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is missing. Add it to a .env file beside vector_store.py, "
            "then run this program again."
        )
    return OpenAIEmbeddings(api_key=api_key)


def create_vector_store(documents: Iterable[Document]) -> Chroma:
    document_list = list(documents)
    if not document_list:
        raise ValueError("Cannot create a vector store without documents.")

    return Chroma.from_documents(
        documents=document_list,
        embedding=get_embeddings(),
        persist_directory=CHROMA_DB_DIRECTORY,
    )


def load_vector_store() -> Chroma:
    return Chroma(
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DB_DIRECTORY,
    )


def build_vector_store() -> Chroma:
    pdf_documents = load_pdf_documents()
    chunks = split_documents(pdf_documents)
    return create_vector_store(chunks)


if __name__ == "__main__":
    build_vector_store()
    print(f"Created/updated Chroma database in {CHROMA_DB_DIRECTORY}.")
