from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


def split_documents(pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []

    for page in pages:

        page_chunks = splitter.split_text(
            page["text"]
        )

        for chunk_index, chunk in enumerate(
            page_chunks
        ):

            chunks.append(
                {
                    "text": chunk,
                    "page": page["page"],
                    "source": page["source"],
                    "chunk_id": chunk_index
                }
            )

    return chunks