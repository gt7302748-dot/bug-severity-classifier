"""Text cleaning shared by training, prediction and the app."""
import re

MAX_CHARS = 3000  # long descriptions are truncated; the start holds the most signal

_CODE_BLOCK = re.compile(r"\{(code|noformat)[^}]*\}.*?\{\1\}", re.S | re.I)
_URL = re.compile(r"https?://\S+|www\.\S+")
_STACK_LINE = re.compile(r"^\s*at [\w$.<>]+\(.*?\)\s*$", re.M)
_JIRA_MARKUP = re.compile(r"\{(code|noformat|quote|color)[^}]*\}|h[1-6]\.\s|\[~[^\]]*\]")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    """Remove code blocks, stack-trace lines, URLs and Jira markup; lowercase; collapse spaces."""
    if not isinstance(text, str):
        return ""
    text = _CODE_BLOCK.sub(" ", text)
    text = _STACK_LINE.sub(" ", text)
    text = _URL.sub(" url ", text)
    text = _JIRA_MARKUP.sub(" ", text)
    text = _SPACES.sub(" ", text).strip().lower()
    return text[:MAX_CHARS]
