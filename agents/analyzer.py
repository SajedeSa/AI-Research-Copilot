class AnalyzerAgent:
    """
    Agent responsible for preparing
    high-quality prompts for LLM.
    """


    def __init__(self):
        pass



    def build_qa_prompt(
        self,
        question,
        retrieved_documents,
        retrieved_metadata
    ):
        """
        Build academic QA prompt
        using retrieved paper sections.
        """


        context = ""


        for document, metadata in zip(
            retrieved_documents,
            retrieved_metadata
        ):

            source = metadata.get(
                "source",
                "Unknown"
            )

            page = metadata.get(
                "page",
                "Unknown"
            )


            context += f"""

[Source: {source}
Page: {page}]

{document}

-------------------------
"""


        prompt = f"""
You are an expert AI Research Assistant.

Your task is to answer questions about
scientific papers.

IMPORTANT RULES:

1. Use ONLY the provided context.

2. Do NOT use your own knowledge.

3. Do NOT invent information.

4. If the answer is not available in the context,
say:

"I could not find this information in the uploaded papers."

5. Write the answer in an academic style.

6. Structure your answer when possible:

- Definition / Main idea
- Method or Architecture
- Important Details
- Conclusion

7. At the end provide sources:
- Paper name
- Page numbers


=========================

Retrieved Context:

{context}


=========================

Question:

{question}


=========================

Answer:
"""

        return prompt