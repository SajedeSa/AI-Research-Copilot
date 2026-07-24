import chromadb


DB_PATH = "data/chroma_db"


def get_vectorstore():

    client = chromadb.PersistentClient(
        path=DB_PATH
    )

    collection = client.get_or_create_collection(
        name="research_papers"
    )

    return collection


def add_documents(
    collection,
    chunks,
    embeddings,
    paper_name
):

    documents = []

    metadatas = []

    ids = []


    for index, chunk in enumerate(chunks):

        documents.append(
            chunk["text"]
        )


        metadatas.append(
            {
                "page": chunk["page"],
                "source": paper_name,
                "chunk_id": chunk["chunk_id"]
            }
        )


        ids.append(
            f"{paper_name}_{index}"
        )


    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )


def search_collection(
    collection,
    query_embedding,
    n_results=5,
    paper_name=None
):

    where_filter = None


    if paper_name != "All Papers":

        where_filter = {
            "source": paper_name
        }


    return collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=n_results,
        where=where_filter
    )

def get_all_documents(
    collection,
    paper_name=None
):

    if paper_name and paper_name != "All Papers":

        return collection.get(
            where={
                "source": paper_name
            },
            include=[
                "documents",
                "metadatas"
            ]
        )


    return collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )


import re


def exact_search_question(
    collection,
    question_number,
    paper_name=None
):
    """
    Find exactly one numbered question
    in a selected paper.
    """

    if paper_name and paper_name != "All Papers":

        data = collection.get(
            where={
                "source": paper_name
            },
            include=[
                "documents",
                "metadatas"
            ]
        )

    else:

        data = collection.get(
            include=[
                "documents",
                "metadatas"
            ]
        )


    documents = data.get(
        "documents",
        []
    )

    metadatas = data.get(
        "metadatas",
        []
    )


    # الگوهای مختلف شروع سؤال
    patterns = [

        rf"(?i)\bquestion\s+{question_number}\s*[:.]",

        rf"(?i)\bq\s*{question_number}\s*[:.]",

        rf"سؤال\s+{question_number}\s*[:.]",

        rf"سوال\s+{question_number}\s*[:.]"

    ]


    for index, document in enumerate(
        documents
    ):

        for pattern in patterns:

            match = re.search(
                pattern,
                document
            )


            if match:

                # شروع متن سؤال
                start = match.start()


                # متن بعد از شماره سؤال
                remaining_text = document[
                    start:
                ]


                # پیدا کردن سؤال بعدی
                next_question_pattern = (
                    r"(?i)\bquestion\s+\d+\s*[:.]"
                )


                next_match = re.search(
                    next_question_pattern,
                    remaining_text[
                        len(match.group()):
                    ]
                )


                if next_match:

                    end = (
                        len(match.group())
                        + next_match.start()
                    )

                    question_text = (
                        remaining_text[
                            :end
                        ]
                    )

                else:

                    question_text = (
                        remaining_text
                    )


                return {
                    "document": question_text.strip(),
                    "metadata": metadatas[index]
                }


    return None