import re


def to_plain(md: str) -> str:
    """
    Naive markdown to plain text conversion suitable for stripMarkdown=true behavior.
    Strips code fences, inline code, emphasis, headings, and links.
    """
    if not md:
        return md
    text = re.sub(r"```[\s\S]*?```", "", md)  # remove code blocks
    text = re.sub(r"`[^`]+`", "", text)       # remove inline code
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # bold
    text = re.sub(r"\*([^*]+)\*", r"\1", text)      # italics
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)  # headings
    text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", text)       # links
    return text
