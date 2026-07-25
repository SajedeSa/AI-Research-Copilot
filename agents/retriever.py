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



    def _remove_duplicates(
        self,
        documents,
        metadatas,
        max_results=5
    ):
        """
        Remove similar chunks and keep
        page diversity.
        """


        final_documents = []

        final_metadatas = []

        used_pages = set()

        used_text = set()



        for document, metadata in zip(
            documents,
            metadatas
        ):

            page = metadata.get(
                "page",
                None
            )


            # حذف متن‌های کاملاً تکراری
            text_key = document[:200]


            if text_key in used_text:
                continue



            # جلوگیری از چند chunk پشت سر هم
            # از یک صفحه
            if page in used_pages:
                continue



            final_documents.append(
                document
            )


            final_metadatas.append(
                metadata
            )


            used_text.add(
                text_key
            )


            used_pages.add(
                page
            )



            if len(final_documents) >= max_results:
                break



        return (
            final_documents,
            final_metadatas
        )




    def retrieve(
        self,
        question,
        selected_paper="All Papers"
    ):
        """
        Retrieve relevant documents.
        """



        question_number = extract_question_number(
            question
        )



        # ===============================
        # Exact Retrieval
        # ===============================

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




        # ===============================
        # Semantic Retrieval
        # ===============================


        query_embedding = self.model.encode(
            question
        )



        results = search_collection(
            self.collection,
            query_embedding,
            n_results=12,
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




        documents, metadatas = self._remove_duplicates(
            documents,
            metadatas,
            max_results=5
        )



        return {

            "status": "success",

            "mode": "semantic",

            "question": question,

            "paper": selected_paper,

            "documents": documents,

            "metadatas": metadatas

        }