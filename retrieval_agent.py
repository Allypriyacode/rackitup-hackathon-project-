import collections.abc
from langchain_core.documents import Document

from config import chat_model
from vector_store import load_vector_store

DEFAULT_RESULT_COUNT = 4
DATA_DIR = r"C: \Users\KIIT\OneDrive\Documents\HackerRank_AI_Agent_Challenge\practice(CampusMate-AI)\requirements.txt"
def retrieve_documents(
    query: str,
    k: int = DEFAULT_RESULT_COUNT,
) -> list[Document]:
    """Retrieve the documents most relevant to a user query."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    return load_vector_store().similarity_search(query.strip(), k=k)


def format_context(documents: collections.abc.Iterable[Document]) -> str:
    """Format retrieved documents with source and page metadata."""
    formatted: list[str] = []
    for document in documents:
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page")
        location = f"{source}, page {page}" if page is not None else str(source)
        formatted.append(f"[Source: {location}]\n{document.page_content}")
    return "\n\n".join(formatted)


def answer_query(
    query: str,
    k: int = DEFAULT_RESULT_COUNT,
) -> tuple[str, list[Document]]:
    """Answer a question using relevant documents from the Chroma database."""
    documents = retrieve_documents(query, k=k)
    if not documents:
        return (
            "I could not find relevant information in the CampusMate knowledge base.",
            documents,
        )

    context = format_context(documents)
    prompt = (
        "You are CampusMate AI, a helpful campus assistant.\n"
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say that you do not have "
        "enough information. Cite the source file and page when available.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{query.strip()}\n\n"
        "Answer:"
    )
    response = chat_model.invoke(prompt)
    return str(response.content), documents


if __name__ == "__main__":
    question = input("Ask CampusMate AI: ").strip()
    answer, retrieved_documents = answer_query(question)
    print(f"\n{answer}")

    if retrieved_documents:
        print("\nSources:")
        for document in retrieved_documents:
            source = document.metadata.get("source", "Unknown source")
            page = document.metadata.get("page")
            print(f"- {source}" + (f", page {page}" if page is not None else ""))
