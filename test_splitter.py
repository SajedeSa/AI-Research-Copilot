from rag.embedding import load_embedding_model
from rag.vectorstore import get_vectorstore

from agents.retriever import RetrieverAgent
from agents.analyzer import AnalyzerAgent
from models.llm import LocalLLM



print("Loading embedding model...")

embedding_model = load_embedding_model()



print("Loading vector database...")

collection = get_vectorstore()



print("Loading agents...")

retriever = RetrieverAgent(
    collection,
    embedding_model
)


analyzer = AnalyzerAgent()


llm = LocalLLM()



question = """
What is AgentPRM?
"""



print("\nRetrieving documents...")


retrieval_result = retriever.retrieve(
    question,
    "All Papers"
)



print("\nRetrieval mode:")

print(
    retrieval_result["mode"]
)



if retrieval_result["status"] != "success":

    print(
        retrieval_result["message"]
    )

    exit()



documents = retrieval_result[
    "documents"
]


metadatas = retrieval_result[
    "metadatas"
]



print(
    "Number of retrieved documents:",
    len(documents)
)



print("\nBuilding prompt...")


prompt = analyzer.build_qa_prompt(
    question,
    documents,
    metadatas
)



print("\nGenerating answer...\n")



answer = llm.generate(
    prompt
)



print("=" * 50)

print(answer)

print("=" * 50)