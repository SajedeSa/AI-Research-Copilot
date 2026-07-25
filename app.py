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



# =====================================================
# Page Config
# =====================================================

st.set_page_config(
    page_title="AI Research Copilot",
    page_icon="🔬",
    layout="wide"
)



# =====================================================
# Custom Style
# =====================================================

st.markdown(
    """
    <style>

    .answer-box {

        background-color: #f8f9fa;

        padding: 20px;

        border-radius: 12px;

        border: 1px solid #ddd;

        font-size: 16px;

        line-height: 1.7;

    }


    .source-box {

        display: inline-block;

        background-color: #eef2ff;

        padding: 6px 12px;

        border-radius: 20px;

        margin: 4px;

        font-size: 13px;

    }


    .context-box {

        background-color: #fafafa;

        padding: 15px;

        border-radius: 10px;

        border: 1px solid #e5e5e5;

        line-height: 1.6;

    }


    </style>
    """,
    unsafe_allow_html=True
)



st.title(
    "🔬 AI Research Copilot"
)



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

st.subheader(
    "📄 Upload Research Papers"
)


uploaded_files = st.file_uploader(
    "Select PDF files",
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
            f"{paper_name} added."
        )



# =====================================================
# Knowledge Base
# =====================================================


st.divider()


st.subheader(
    "📚 Knowledge Base"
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
    "Search scope",
    ["All Papers"] + paper_names
)



# =====================================================
# Summary
# =====================================================


st.divider()


st.subheader(
    "📝 Research Paper Summary"
)



if st.button(
    "Generate Summary"
):


    with st.spinner(
        "Generating summary..."
    ):


        summary_result = pipeline.summarize(
            selected_paper
        )



    st.markdown(
        f"""
        <div class="answer-box">

        {summary_result["summary"]}

        </div>
        """,
        unsafe_allow_html=True
    )



    st.subheader(
        "Sources"
    )


    for source in summary_result["sources"]:


        st.markdown(
            f"""
            <span class="source-box">
            {source['paper']} |
            Page {source['page']}
            </span>
            """,
            unsafe_allow_html=True
        )



# =====================================================
# Question Answering
# =====================================================


st.divider()


st.subheader(
    "💡 Ask Research Question"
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


    st.subheader(
        "Answer"
    )


    # Clean model output
    answer = result["answer"]

    answer = answer.replace(
        "<div>",
        ""
    ).replace(
        "</div>",
        ""
    )


    st.container().markdown(
        answer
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
                f"""
**Context {index+1}**

{metadata['source']} | Page {metadata['page']}

---
{document}
"""
            )