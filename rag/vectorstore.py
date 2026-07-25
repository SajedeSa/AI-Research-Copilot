import chromadb
import re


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



def is_reference_chunk(text):
    """
    Detect bibliography/reference chunks.
    """

    text_lower = text.lower()


    reference_patterns = [

        r"\barxiv\b",

        r"\bpreprint\b",

        r"\bdoi\b",

        r"\bproceedings\b",

        r"\bvol\.\b",

        r"\bpp\.\b",

        r"\[\d+\]",

    ]


    score = 0


    for pattern in reference_patterns:

        if re.search(
            pattern,
            text_lower
        ):

            score += 1


    # تعداد زیاد citation نشانه Reference است
    if score >= 2:

        return True


    return False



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


    # ابتدا تعداد بیشتری بگیر
    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=max(
            n_results * 3,
            10
        ),
        where=where_filter
    )


    documents = results.get(
        "documents",
        [[]]
    )[0]


    metadatas = results.get(
        "metadatas",
        [[]]
    )[0]


    filtered_documents = []
    filtered_metadatas = []


    for document, metadata in zip(
        documents,
        metadatas
    ):

        if not is_reference_chunk(
            document
        ):

            filtered_documents.append(
                document
            )

            filtered_metadatas.append(
                metadata
            )


        if len(filtered_documents) >= n_results:

            break



    return {

        "documents": [
            filtered_documents
        ],

        "metadatas": [
            filtered_metadatas
        ]

    }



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



def exact_search_question(
    collection,
    question_number,
    paper_name=None
):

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

                start = match.start()

                remaining_text = document[start:]


                return {

                    "document": remaining_text.strip(),

                    "metadata": metadatas[index]

                }


    return None