# ReAct Agent Implementation

A simple Python implementation of the **ReAct** (Reasoning + Acting) pattern for AI agents using native Python without complex frameworks.

## What is ReAct?

ReAct is a paradigm where agents combine **reasoning** and **acting** in an interleaved manner. The agent:
1. **Reasons** about the problem step by step
2. **Acts** by executing tools to gather information  
3. **Observes** the results and continues the reasoning loop

This approach enables LLMs to solve complex tasks that require external information by dynamically choosing which actions to take based on their reasoning.

## Project Purpose

This implementation demonstrates how to build a ReAct agent using:
- Native Python without ML frameworks
- Groq API for LLM inference
- Automatic tool execution and observation feedback
- Colored terminal output for clear visualization of the agent's reasoning process

## Features

- 🧠 **Step-by-step reasoning** displayed with thoughts
- 🛠️ **Tool execution** with automatic function signature generation
- 👀 **Real-time observation** of tool results
- 🎨 **Colorful terminal output** for easy debugging
- 🔧 **Easy tool creation** with the `@tool` decorator

## Dependencies

- `groq>=0.30.0` - LLM API access
- `pydantic>=2.11.7` - Data validation
- `colorama>=0.4.6` - Terminal colors
- `python-dotenv>=1.1.1` - Environment management

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install groq pydantic colorama python-dotenv
   ```

## Setup

1. Create a `.env` file with your API credentials:
   ```env
   API_KEY=your_groq_api_key_here
   MODEL_NAME=llama3-8b-8192
   ```

2. Get your Groq API key from [groq.com](https://groq.com)

## Usage

Run the example:
```bash
python main.py
```

The agent will execute the main loop, demonstrating:
- How it reasons about the user's question
- When and how it calls tools
- How it processes tool results
- Final response generation

## Example Output

```
User: What is the weather in Tokyo?
Thought: I need to get the weather information for Tokyo
Tool call: {"name": "get_weather", "arguments": {"city": "Tokyo"}, "id": 0}
Observation: get_weather: The weather in Tokyo is sunny.
Assistant: The weather in Tokyo is sunny.
```

## Adding Custom Tools

Create tools easily with the `@tool` decorator:

```python
from tool import tool

@tool
def my_custom_function(param1: str, param2: int):
    """
    Custom tool description here.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
    """
    return f"Processed {param1} with {param2}"
```

The decorator automatically generates JSON schemas compatible with LLMs and handles type conversion.

## Architecture

- `react_agent.py` - Core ReAct implementation
- `tool.py` - Tool decorator and function signature generation  
- `printing.py` - Colored terminal output
- `utils.py` - XML tag extraction utilities
- `main.py` - Example usage
