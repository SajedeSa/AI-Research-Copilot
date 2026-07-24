from models.llm import LocalLLM


llm = LocalLLM()


answer = llm.generate(
    "Explain Retrieval Augmented Generation in one paragraph."
)


print(answer)