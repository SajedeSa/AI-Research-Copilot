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
        Build strict academic QA prompt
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
You are an academic research assistant.

Your task is to answer questions about a
scientific paper.

You MUST answer ONLY from the provided
retrieved context.

STRICT RULES:

1. Do not use external knowledge.

2. Do not guess missing information.

3. Do not add examples, explanations,
or applications that are not explicitly
mentioned in the context.

4. Keep the terminology exactly as used
in the paper.

5. Important terminology:

- PRM = Process Reward Model.
- AgentPRM = Agent Process Reward Model framework.

6. Never say:
"AgentPRM stands for Process Reward Model."

7. If the answer is not clearly available
in the context, write:

"I could not find this information in the uploaded papers."

8. When defining a method or framework, do not replace
the name of the framework with the meaning of its components.

Example:
AgentPRM is not "Process Reward Model".
AgentPRM is a framework that uses Process Reward Models.

Answer format:

Definition:
Define the entity exactly as named in the paper.
Do not expand names unless explicitly provided.

Method:
Main training procedure or framework steps.

Key Details:
Important technical points only.

Conclusion:
One short summary sentence.


Do not include:
- citations
- page numbers
- source names
- references


=========================

Context:

{context}


=========================

Question:

{question}


=========================

Answer:
"""

        return prompt