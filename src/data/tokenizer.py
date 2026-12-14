import re


def tokenize_en(text):
    return re.findall(
        r"[a-zA-Z]+(?:'[a-zA-Z]+)?|[0-9]+|[^\w\s]",
        text.lower(),
    )


def tokenize_zh(text):
    return [
        char
        for char in text
        if not char.isspace()
    ]
