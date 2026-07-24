import streamlit as st
import tempfile
from agents.retriever import RetrieverAgent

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


st.set_page_config(
    page_title="AI Research Copilot",
    page_icon="🔬",
    layout="wide"
)


st.title("🔬 AI Research Copilot")


@st.cache_resource
def get_embedding_model():

    return load_embedding_model()


@st.cache_resource
def get_collection():

    return get_vectorstore()


model = get_embedding_model()

collection = get_collection()

retriever = RetrieverAgent(
    collection,
    model
)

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


            chunk_texts = [
                chunk["text"]
                for chunk in chunks
            ]


            embeddings = create_embeddings(
                chunk_texts,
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


    else:

        st.info(
            "This paper has already been processed."
        )


st.divider()


st.subheader(
    "Knowledge Base"
)


st.write(
    f"Stored chunks: {collection.count()}"
)

stored_data = collection.get(
    include=["metadatas"]
)


paper_names = sorted(
    list(
        set(
            metadata["source"]
            for metadata in
            stored_data["metadatas"]
        )
    )
)


paper_options = [
    "All Papers"
] + paper_names


selected_paper = st.selectbox(
    "Search in:",
    paper_options
)

question = st.text_input(
    "Ask a question"
)

if question:

    response = retriever.retrieve(
        question,
        selected_paper
    )

    if not response["status"]:

        st.error(
            response["message"]
        )

    else:

        # ---------- Exact ----------

        if response["mode"] == "exact":

            st.subheader(
                "Exact Match"
            )

            st.write(
                response["documents"][0]
            )

            metadata = response[
                "metadatas"
            ][0]

            st.caption(
                f"{metadata['source']} | "
                f"Page {metadata['page']}"
            )

        # ---------- Semantic ----------

        else:

            st.subheader(
                "Relevant Sections"
            )

            for index, document in enumerate(
                response["documents"]
            ):

                metadata = response[
                    "metadatas"
                ][index]

                with st.expander(

                    f"Result {index+1} | "

                    f"{metadata['source']} | "

                    f"Page {metadata['page']}"

                ):

                    st.write(
                        document
                    )