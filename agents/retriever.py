from rag.query_router import extract_question_number

from rag.vectorstore import (
    search_collection,
    exact_search_question
)


class RetrieverAgent:
    """
    Agent responsible for retrieving
    relevant information from papers.
    """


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
        """
        Retrieve relevant documents.

        Returns a unified structure
        for Analyzer and LLM.
        """


        # Detect question number
        question_number = extract_question_number(
            question
        )


        # ==================================
        # Exact Question Retrieval
        # ==================================

        if question_number is not None:

            exact_result = exact_search_question(
                self.collection,
                question_number,
                selected_paper
            )


            if exact_result:

                return {

                    "status": "success",

                    "mode": "exact",

                    "question": question,

                    "paper": selected_paper,

                    "documents": [
                        exact_result["document"]
                    ],

                    "metadatas": [
                        exact_result["metadata"]
                    ]

                }



        # ==================================
        # Semantic Retrieval
        # ==================================

        query_embedding = self.model.encode(
            question
        )


        results = search_collection(
            self.collection,
            query_embedding,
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



        if not documents:

            return {

                "status": "failed",

                "mode": "none",

                "question": question,

                "paper": selected_paper,

                "documents": [],

                "metadatas": [],

                "message":
                    "No relevant information found."

            }



        return {

            "status": "success",

            "mode": "semantic",

            "question": question,

            "paper": selected_paper,

            "documents": documents,

            "metadatas": metadatas

        }