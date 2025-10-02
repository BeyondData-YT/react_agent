"""
Implementation of a ReAct (Reasoning + Acting) agent for LLM interaction.

The ReAct agent implements a reasoning pattern that combines:
- Reasoning: The LLM reasons about the problem step by step
- Acting: The LLM executes actions (tools) to obtain information
- Observing: The LLM observes the results of the actions

This module uses the Groq API to generate responses and handles
tool execution automatically.
"""

import json
from tool import Tool
from groq import Groq
from utils import extract_tag_content
from printing import print_query, print_response, print_thought, print_tool_call, print_observation

SYSTEM_PROMPT = """
You are an expert assistant who can solve any task. You operate by running a loop with: Reasoning, Action and Observation. You should first read the user query and understand the task. Then, you should decide if you need to use a tool to assist with the task; if so, you should call the tool with the appropriate arguments. Then, you should observe the result of the tool call, analyze it, and decide your next action. You should continue this process until you have completed the task.

You are provided with function signatures within <tools></tools> XML tags.
You may call one or more functions to assist with the user query. Don't make assumptions about what values to plug into functions. 
Pay special attention to the properties 'types'. You should use those types as in a Python dict.
For each function call return a JSON object with function name and arguments within <tool_call></tool_call> XML tags as follows:

<tool_call>
{"name": <function-name>,"arguments": <args-dict>,  "id": <monotonically-increasing-id>}
</tool_call>

Here is an example:
<question>What's the current temperature in Medellin?</question>
<thought>I need to get the current weather in Medellin</thought>
<tool_call>{"name": "get_current_weather","arguments": {"location": "Medellin", "unit": "celsius"}, "id": 0}</tool_call>

You will be called again with this:
<observation>{0: {"temperature": 25, "unit": "celsius"}}</observation>

You then output:
<response>The current temperature in Medellin is 25 degrees Celsius</response>

Additional constraints:
- If the user asks you something unrelated to any of the tools above, answer freely enclosing your answer with <response></response> tags.

Here is the list of tools you can use:
<tools>
{tools_signatures}
</tools>
"""

class ReactAgent:
    """
    ReAct agent that implements the Reasoning + Acting pattern to solve tasks.
    
    The agent maintains a conversation with an LLM, allowing the model to:
    1. Reason about the problem (<thought> tags)
    2. Execute tools when necessary (<tool_call> tags)
    3. Observe the results (<observation> tags)
    4. Provide a final response (<response> tags)
    
    Attributes:
        model_name (str): Name of the Groq model to use.
        api_key (str): API key for Groq.
        client (Groq): Groq client to generate responses.
        messages (list): Conversation message history.
        tools (list[Tool]): List of tools available to the agent.
        tools_dict (dict): Dictionary of tools indexed by name.
        tools_signatures (str): Tool signatures in XML format.
    """
    
    def __init__(
        self,
        model_name: str,
        api_key: str,
        tools: list[Tool],
        system_prompt: str = SYSTEM_PROMPT
    ):
        """
        Initializes the ReAct agent.
        
        Args:
            model_name (str): Name of the Groq model to use.
            api_key (str): API key to access Groq.
            tools (list[Tool]): List of tools the agent can use.
            system_prompt (str, optional): System prompt. Defaults to SYSTEM_PROMPT.
            
        Raises:
            Exception: If there are connectivity issues with Groq or invalid keys.
        """
        self.model_name = model_name
        self.api_key = api_key
        self.client = Groq(api_key=self.api_key)
        self.messages = []
        self.tools = tools if isinstance(tools, list) else [tools]
        self.tools_dict = {tool.name: tool for tool in self.tools}
        self.tools_signatures = self.collect_tools_signatures()
        
        formatted_prompt = system_prompt.replace("{tools_signatures}", self.tools_signatures)
        self.update_messages(formatted_prompt, "system")
        
    def update_messages(self, message: str, role: str):
        """
        Adds a message to the conversation history.
        
        Args:
            message (str): The message content.
            role (str): The message role ("system", "user", "assistant").
        """
        self.messages.append({"role": role, "content": message})
        
    def collect_tools_signatures(self):
        """
        Collects the signatures of all tools in XML format.
        
        Returns:
            str: String with all tool signatures wrapped in <tool> tags.
        """
        return ''.join([f"<tool>{tool.func_signature}</tool>" for tool in self.tools])
    
    def run_tool(self, tool_calls: list):
        """
        Executes a list of tool calls.
        
        Args:
            tool_calls (list): List of JSON strings with tool calls.
            
        Returns:
            dict: Dictionary with results indexed by each call's ID.
            
        Raises:
            json.JSONDecodeError: If calls are not in valid JSON format.
            KeyError: If attempting to call a non-existent tool.
        """
        observations = {}
        for tool_call in tool_calls:
            tool_call_json = json.loads(tool_call)
            tool_name = tool_call_json["name"]
            tool = self.tools_dict[tool_name]
            
            result = tool(**tool_call_json["arguments"])
            observations[tool_call_json["id"]] = result
            
            print_observation(f"{tool_name}: {result}")
        return observations
        
    def generate_completion(self):
        """
        Generates an LLM response using the current message history.
        
        Returns:
            str: The response generated by the LLM.
            
        Raises:
            Exception: If there are connectivity issues or API limits.
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=self.messages
        ).choices[0].message.content
        self.update_messages(response, "assistant")
        
        return response

    def run(self, user_query: str, max_steps: int = 10):
        """
        Executes the main ReAct agent loop to respond to a query.
        
        The method implements the ReAct pattern:
        1. Adds the user query
        2. Generates LLM responses in loop
        3. Extracts and processes thoughts, tool calls and observations
        4. Continues until getting a final response or reaching max_steps
        
        Args:
            user_query (str): The user query or question.
            max_steps (int, optional): Maximum number of iterations. Defaults to 10.
            
        Returns:
            str: The agent's final response.
        """
        print_query(user_query)
        self.update_messages(user_query, "user")
        
        for _ in range(max_steps):
            completion = self.generate_completion()
            
            response = extract_tag_content(completion, "response")
            if response.found:
                print_response(response.content[0])
                return response.content[0]
            
            thought = extract_tag_content(completion, "thought")
            if thought.found:
                print_thought(thought.content[0])
                self.update_messages(f"<thought>{thought.content[0]}</thought>", "assistant")
            
            tool_calls = extract_tag_content(completion, "tool_call")
            if tool_calls.found:
                print_tool_call(tool_calls.content[0])
                observations = self.run_tool(tool_calls.content)
                self.update_messages(f"<observation>{json.dumps(observations)}</observation>", "assistant")

        return self.generate_completion()