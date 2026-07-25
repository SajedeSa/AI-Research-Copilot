class SummarizerAgent:

    """
    Agent responsible for generating
    research paper summaries.
    """


    def __init__(
        self
    ):
        pass



    def build_summary_prompt(
        self,
        documents,
        metadatas
    ):


        context = ""


        for document, metadata in zip(
            documents,
            metadatas
        ):

            context += f"""

Source:
{metadata.get("source")}

Page:
{metadata.get("page")}


{document}

----------------------

"""


        prompt = f"""

You are an expert AI research assistant.

Summarize the research paper based ONLY
on the provided context.

Structure the summary as:

1. Research Problem

2. Main Contribution

3. Proposed Method

4. Experimental Setup

5. Results

6. Limitations


Do not use external knowledge.

Context:

{context}


Summary:

"""


        return prompt