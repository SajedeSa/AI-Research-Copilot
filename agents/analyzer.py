class AnalyzerAgent:
    """
    Agent responsible for preparing
    controlled academic prompts.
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
        Build strict extraction prompt
        for academic paper QA.
        """


        context = ""


        for index, document in enumerate(
            retrieved_documents
        ):

            context += f"""
Context {index + 1}:

{document}

---
"""



        prompt = f"""
You are an academic paper QA system.

Answer the question ONLY from the context.

You must extract information.
Do not explain from your own knowledge.


RULES:

1. Every statement must be directly supported
by the context.

2. Do not add missing details.

3. Do not infer conclusions.

4. Do not add examples.

5. Keep technical names unchanged.


IMPORTANT:

PRM = Process Reward Model.

AgentPRM is a framework name.

AgentPRM does NOT mean:
"Process Reward Model"


If the answer is not available, write:

I could not find this information in the uploaded papers.


Use EXACTLY this format:


Definition:
[Definition from context]


Method:
[Steps or procedure from context]


Key Details:
[Technical facts from context]


Conclusion:
[One sentence summary]


Context:

{context}


Question:

{question}


Answer:
"""

        return prompt