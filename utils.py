import re
from pydantic import BaseModel

class TagContent(BaseModel):
    """
    Model representing content extracted from XML tags.
    
    Attributes:
        content (list[str]): List of contents found within the tags.
        found (bool): Indicates whether the tags were found in the text.
    """
    content: list[str]
    found: bool
    
def extract_tag_content(text: str, tag: str) -> TagContent:
    """
    Extracts content from specific XML tags in a text.
    
    Args:
        text (str): The text to search for tags in.
        tag (str): The tag name to search for (without < > symbols).
        
    Returns:
        TagContent: Object containing the found content and an indicator
                    of whether the tags were found.

    """
    pattern = rf"<{tag}>(.*?)</{tag}>"
    match = re.findall(pattern, text, re.DOTALL)
    
    return TagContent(
        content=[c.strip() for c in match],
        found=bool(match)
    )