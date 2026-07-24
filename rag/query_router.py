import re


def extract_question_number(query):
    """
    Extract question number from queries such as:

    Question 99
    question 99
    سؤال 99
    سوال شماره 99
    """

    patterns = [
        r"\bquestion\s*(?:number\s*)?(\d+)\b",
        r"\bq\s*(\d+)\b",
        r"سؤال\s*(?:شماره\s*)?(\d+)",
        r"سوال\s*(?:شماره\s*)?(\d+)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            query,
            re.IGNORECASE
        )

        if match:

            return int(
                match.group(1)
            )

    return None


def is_numbered_question(query):

    return (
        extract_question_number(query)
        is not None
    )