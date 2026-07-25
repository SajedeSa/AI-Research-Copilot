from rag.embedding import load_embedding_model
from rag.vectorstore import get_vectorstore

from models.llm import LocalLLM
from agents.pipeline import ResearchPipeline


print("Loading embedding model...")

embedding_model = load_embedding_model()



print("Loading vector database...")

collection = get_vectorstore()



print("Loading pipeline...")

llm = LocalLLM()


pipeline = ResearchPipeline(
    collection,
    embedding_model,
    llm
)



question = """
What is AgentPRM?
"""



print("\nRunning pipeline...\n")


result = pipeline.ask(
    question,
    "All Papers"
)



print("=" * 50)

print(
    result["answer"]
)

print("=" * 50)



print("\nSources:")


for metadata in result["metadatas"]:

    print(
        f"{metadata['source']} | Page {metadata['page']}"
    )