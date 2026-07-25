import streamlit as st
import tempfile

from rag.loader import load_pdf
from rag.splitter import split_documents
from rag.embedding import (
    load_embedding_model,
    create_embeddings
)

from rag.vectorstore import (
    get_vectorstore,
    add_documents,
)

from models.llm import LocalLLM
from agents.pipeline import ResearchPipeline


st.set_page_config(
    page_title="AI Research Copilot",
    page_icon="🔬",
    layout="wide"
)


st.title("🔬 AI Research Copilot")


# =====================================================
# Load Models
# =====================================================

@st.cache_resource
def get_embedding_model():

    return load_embedding_model()



@st.cache_resource
def get_collection():

    return get_vectorstore()



@st.cache_resource
def get_llm():

    return LocalLLM()



model = get_embedding_model()

collection = get_collection()

llm = get_llm()


pipeline = ResearchPipeline(
    collection,
    model,
    llm
)



# =====================================================
# Upload Papers
# =====================================================

uploaded_files = st.file_uploader(
    "Upload research papers",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    existing_papers = st.session_state.get(
        "processed_papers",
        []
    )


    for uploaded_file in uploaded_files:

        paper_name = uploaded_file.name


        if paper_name in existing_papers:
            continue


        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(
                uploaded_file.getbuffer()
            )

            pdf_path = temp_file.name



        with st.spinner(
            f"Processing {paper_name}..."
        ):

            pages = load_pdf(
                pdf_path
            )


            chunks = split_documents(
                pages
            )


            texts = [
                chunk["text"]
                for chunk in chunks
            ]


            embeddings = create_embeddings(
                texts,
                model
            )


            add_documents(
                collection,
                chunks,
                embeddings,
                paper_name
            )



        existing_papers.append(
            paper_name
        )


        st.session_state[
            "processed_papers"
        ] = existing_papers


        st.success(
            f"{paper_name} added successfully."
        )



# =====================================================
# Knowledge Base
# =====================================================

st.divider()


st.subheader(
    "Knowledge Base"
)


st.info(
    f"Stored chunks: {collection.count()}"
)


stored_data = collection.get(
    include=["metadatas"]
)



paper_names = sorted(
    list(
        set(
            metadata["source"]
            for metadata in stored_data["metadatas"]
        )
    )
)



selected_paper = st.selectbox(
    "Search in:",
    ["All Papers"] + paper_names
)



# =====================================================
# Paper Summary
# =====================================================

st.divider()


st.subheader(
    "Research Paper Summary"
)


if st.button(
    "Generate Summary"
):

    with st.spinner(
        "Generating paper summary..."
    ):

        summary_result = pipeline.summarize(
            selected_paper
        )


    st.markdown(
        summary_result["summary"]
    )


    st.subheader(
        "Summary Sources"
    )


    for source in summary_result["sources"]:

        st.caption(
            f"{source['paper']} | "
            f"Page {source['page']}"
        )



# =====================================================
# Question Answering
# =====================================================

st.divider()


st.subheader(
    "Ask Research Question"
)



question = st.text_input(
    "Question"
)



if question:

    with st.spinner(
        "Generating answer..."
    ):

        result = pipeline.ask(
            question,
            selected_paper
        )


    st.divider()


    st.subheader(
        "Answer"
    )


    st.markdown(
        result["answer"]
    )



    st.subheader(
        "Sources"
    )


    for source in result["sources"]:

        st.caption(
            f"{source['paper']} | "
            f"Page {source['page']}"
        )



    with st.expander(
        "Retrieved Context"
    ):


        for index, document in enumerate(
            result["documents"]
        ):


            metadata = result["metadatas"][index]


            st.markdown(
                f"**Context {index+1}**  \n"
                f"{metadata['source']} | "
                f"Page {metadata['page']}"
            )


            st.write(
                document
            )