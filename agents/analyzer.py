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


        for index, document in enumerate(
            retrieved_documents
        ):

            context += f"""

[Context {index + 1}]

{document}

-------------------------

"""



        prompt = f"""
You are an academic AI research assistant.

Your task is to answer questions about
scientific papers using ONLY the provided context.

STRICT RULES:

1. Use only information explicitly available
in the context.

2. Do not use your own knowledge.

3. Do not expand abbreviations unless the
meaning exists in the context.

4. Preserve the exact terminology used in
the paper.

5.Important terminology:

- PRM means Process Reward Model.
- AgentPRM refers to the Agent Process Reward Model framework.
- Do not say that AgentPRM stands for Process Reward Model.

6. Do not invent architectures, algorithms,
models, or results.

7. If information is missing, answer:

"I could not find this information in the uploaded papers."


Your answer MUST follow this exact format:

Definition:
(one or two sentences)

Method:
(explain the main components)

Key Details:
(list important technical points)

Conclusion:
(short summary)


Do not include:
- page numbers
- citations
- source names
- references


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