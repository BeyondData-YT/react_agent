"""
Main file to demonstrate the use of the ReAct agent.
Sets up an example tool and executes the agent with a query.
"""

from tool import tool
from react_agent import ReactAgent
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

@tool
def get_weather(city: str):
    """
    Gets the weather for a specific city.
    
    Args:
        city: The city to get the weather for.
        
    Returns:
        The weather in the city.
    """
    return f"The weather in {city} is sunny."

def main():
    """
    Main function that configures and executes the ReAct agent.
    
    Creates an example tool (get_weather), initializes the agent
    with the Groq model and executes a test query.
    """
    tools = [get_weather]
    
    agent = ReactAgent(model_name=MODEL_NAME, api_key=API_KEY, tools=tools)
    agent.run("What is the weather in Tokyo?")


if __name__ == "__main__":
    main()

