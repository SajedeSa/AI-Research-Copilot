from rag.query_router import extract_question_number

from rag.vectorstore import (
    search_collection,
    exact_search_question
)


class RetrieverAgent:

    def __init__(
        self,
        collection,
        embedding_model
    ):

        self.collection = collection
        self.model = embedding_model


    def retrieve(
        self,
        question,
        selected_paper="All Papers"
    ):

        question_number = extract_question_number(
            question
        )

        # -----------------------------
        # Exact Search
        # -----------------------------

        if question_number is not None:

            result = exact_search_question(
                self.collection,
                question_number,
                selected_paper
            )

            if result is not None:

                return {

                    "status": True,

                    "mode": "exact",

                    "documents": [
                        result["document"]
                    ],

                    "metadatas": [
                        result["metadata"]
                    ]

                }

        # -----------------------------
        # Semantic Search
        # -----------------------------

        embedding = self.model.encode(
            question
        )

        results = search_collection(
            self.collection,
            embedding,
            n_results=5,
            paper_name=selected_paper
        )

        documents = results.get(
            "documents",
            [[]]
        )[0]

        metadatas = results.get(
            "metadatas",
            [[]]
        )[0]

        if len(documents) == 0:

            return {

                "status": False,

                "message": "No relevant information found."

            }

        return {

            "status": True,

            "mode": "semantic",

            "documents": documents,

            "metadatas": metadatas

        }