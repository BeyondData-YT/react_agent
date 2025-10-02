"""
Console color printing utilities module.
Used to display different types of ReAct agent messages in a visually differentiated way.
"""

import colorama
from colorama import Fore, Style

colorama.init(autoreset=True)

def print_query(query: str):
    """
    Prints the user query in cyan color.
    
    Args:
        query (str): The user query or question.
    """
    print(Fore.CYAN + Style.BRIGHT + "User: " + query)

def print_response(response: str):
    """
    Prints the assistant's final response in green color.
    
    Args:
        response (str): The assistant's final response.
    """
    print(Fore.GREEN + Style.BRIGHT + "Assistant: " + response)
    
def print_thought(thought: str):
    """
    Prints the LLM's reasoning process in blue color.
    
    Args:
        thought (str): The LLM's thought or reasoning.
    """
    print(Fore.BLUE + Style.BRIGHT + "Thought: " + thought)
    
def print_tool_call(tool_call: str):
    """
    Prints the tool call in yellow color.
    
    Args:
        tool_call (str): The tool call in JSON format.
    """
    print(Fore.YELLOW + Style.BRIGHT + "Tool call: " + tool_call)
    
def print_observation(observation: str):
    """
    Prints the tool result in magenta color.
    
    Args:
        observation (str): The result obtained from executing a tool.
    """
    print(Fore.MAGENTA + Style.BRIGHT + "Observation: " + observation)
