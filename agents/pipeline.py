from agents.retriever import RetrieverAgent
from agents.analyzer import AnalyzerAgent
from agents.summarizer import SummarizerAgent


class ResearchPipeline:


    def __init__(
        self,
        collection,
        embedding_model,
        llm
    ):

        self.retriever = RetrieverAgent(
            collection,
            embedding_model
        )

        self.analyzer = AnalyzerAgent()

        self.summarizer = SummarizerAgent()

        self.llm = llm



    # =================================================
    # Question Answering
    # =================================================

    def ask(
        self,
        question,
        selected_paper="All Papers"
    ):


        retrieval = self.retriever.retrieve(
            question,
            selected_paper
        )


        if retrieval["status"] is False:

            return {

                "answer":
                "No relevant information found.",

                "documents": [],

                "metadatas": [],

                "sources": []

            }



        documents = retrieval["documents"]

        metadatas = retrieval["metadatas"]



        prompt = self.analyzer.build_qa_prompt(
            question,
            documents,
            metadatas
        )


        answer = self.llm.generate(
            prompt
        )



        sources = self._extract_sources(
            metadatas
        )


        return {

            "answer": answer,

            "documents": documents,

            "metadatas": metadatas,

            "sources": sources

        }



    # =================================================
    # Paper Summarization
    # =================================================

    def summarize(
        self,
        selected_paper="All Papers"
    ):


        retrieval = self.retriever.retrieve(
            "Provide complete information about this research paper.",
            selected_paper
        )


        if retrieval["status"] is False:

            return {

                "summary":
                "No information found.",

                "documents": [],

                "metadatas": [],

                "sources": []

            }



        documents = retrieval["documents"]

        metadatas = retrieval["metadatas"]



        prompt = self.summarizer.build_summary_prompt(
            documents,
            metadatas
        )


        summary = self.llm.generate(
            prompt
        )



        sources = self._extract_sources(
            metadatas
        )



        return {

            "summary": summary,

            "documents": documents,

            "metadatas": metadatas,

            "sources": sources

        }



    # =================================================
    # Helper
    # =================================================

    def _extract_sources(
        self,
        metadatas
    ):


        sources = []


        for metadata in metadatas:


            source = {

                "paper":
                metadata.get(
                    "source",
                    "Unknown"
                ),


                "page":
                metadata.get(
                    "page",
                    "Unknown"
                )

            }


            if source not in sources:

                sources.append(
                    source
                )


        return sources