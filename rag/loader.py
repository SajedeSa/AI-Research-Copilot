import fitz


def load_pdf(file_path):
    """
    Extract text from PDF file
    """

    document = fitz.open(file_path)

    text = ""

    for page in document:
        text += page.get_text()

    document.close()

    return text