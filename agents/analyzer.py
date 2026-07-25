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
        Build strict academic prompt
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
You are an academic AI assistant.

Your task is to answer the question using ONLY
the retrieved context.

The answer must contain ONLY information that is
explicitly stated in the context.

STRICT FACTUAL RULES:

1. Do not use external knowledge.

2. Do not infer reasons, motivations,
advantages, or purposes.

3. Do not add explanations that are not directly
written in the context.

4. Do not combine facts to create new conclusions.

5. Do not introduce examples or applications.

6. Preserve the exact terminology from the paper.

7. If a technical detail is not explicitly available,
do not mention it.

Terminology:

- PRM means Process Reward Model.

- AgentPRM is the name of a framework.
It is NOT the expansion of PRM.

Never write:

"AgentPRM stands for Process Reward Model"


If the answer cannot be found clearly in the
context, write exactly:

"I could not find this information in the uploaded papers."


OUTPUT FORMAT:

Definition:
Only define the framework or concept using
information explicitly stated in the context.

Method:
Describe only the training procedure or steps
mentioned in the context.

Key Details:
List only technical details directly mentioned.

Conclusion:
Write one short sentence summarizing only
the information above.


DO NOT WRITE:

- Entity
- Methodology
- According to the paper
- The authors show
- Sources
- Citations
- Page numbers
- Additional explanations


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