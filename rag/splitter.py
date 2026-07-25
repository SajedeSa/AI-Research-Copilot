from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

import re



def clean_chunk(text):
    """
    Remove noisy elements from chunks.
    """


    # حذف خطوطی که عمدتاً عدد و جدول هستند
    lines = text.split("\n")


    cleaned_lines = []


    for line in lines:

        line = line.strip()


        if not line:
            continue


        # حذف خطوط جدول مانند
        numbers = re.findall(
            r"\d+\.?\d*",
            line
        )


        if len(numbers) > 5 and len(line) < 200:
            continue


        # حذف Table caption
        if re.match(
            r"^(Table|TABLE)\s+\d+",
            line
        ):
            continue


        cleaned_lines.append(
            line
        )


    text = "\n".join(
        cleaned_lines
    )


    return text.strip()





def split_documents(pages):
    """
    Split scientific paper pages into
    retrieval-friendly chunks.
    """


    splitter = RecursiveCharacterTextSplitter(

        separators=[

            "\n\n",

            "\n",

            ". ",

            "? ",

            "! ",

            "; ",

            ", ",

            " "

        ],


        chunk_size=1200,


        chunk_overlap=300,


        length_function=len,


        is_separator_regex=False

    )



    chunks = []


    global_chunk_id = 0



    for page in pages:


        page_chunks = splitter.split_text(
            page["text"]
        )



        for chunk in page_chunks:


            chunk = clean_chunk(
                chunk
            )


            if len(chunk) < 200:
                continue



            chunks.append(

                {

                    "text": chunk,

                    "page": page["page"],

                    "source": page["source"],

                    "chunk_id": global_chunk_id

                }

            )


            global_chunk_id += 1



    return chunks