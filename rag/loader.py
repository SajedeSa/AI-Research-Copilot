import fitz
import re



def clean_text(text):
    """
    Clean scientific paper text.
    """


    # حذف شماره صفحه‌های تنها
    text = re.sub(
        r"\n\s*\d+\s*\n",
        "\n",
        text
    )


    # حذف خطوط خیلی کوتاه شبیه header/footer
    lines = text.split("\n")


    cleaned_lines = []


    for line in lines:

        line = line.strip()


        if not line:
            continue


        # حذف خطوطی که فقط شماره هستند
        if re.fullmatch(
            r"\d+",
            line
        ):
            continue


        # حذف arxiv headerهای تکراری
        if "arXiv:" in line and len(line) < 80:
            continue


        cleaned_lines.append(
            line
        )


    text = "\n".join(
        cleaned_lines
    )


    return text




def remove_references_section(text):
    """
    Remove bibliography/reference section.
    """


    patterns = [

        r"\nReferences\s*\n",

        r"\nREFERENCES\s*\n",

        r"\nBibliography\s*\n",

        r"\nBIBLIOGRAPHY\s*\n"

    ]


    for pattern in patterns:


        match = re.search(
            pattern,
            text
        )


        if match:

            text = text[
                :match.start()
            ]

            break


    return text





def load_pdf(file_path):
    """
    Extract and clean PDF text page by page.

    Pipeline:

    PDF
     |
    Text extraction
     |
    Remove references
     |
    Remove noise
     |
    Return pages
    """


    document = fitz.open(
        file_path
    )


    pages = []


    stop_reading = False



    for page_number, page in enumerate(
        document,
        start=1
    ):


        if stop_reading:
            break



        text = page.get_text(
            "text"
        )


        if not text:
            continue



        # بررسی شروع References
        reference_match = re.search(
            r"\n(References|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*\n",
            text
        )


        if reference_match:


            text = text[
                :reference_match.start()
            ]


            stop_reading = True



        text = clean_text(
            text
        )



        if len(text) < 300:
            continue



        pages.append(
            {

                "text": text,

                "page": page_number,

                "source": file_path

            }
        )



    document.close()


    return pages