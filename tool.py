"""
Module to convert Python functions into LLM-usable tools.

This module provides functionality to:
- Convert Python types to JSON Schema schemas
- Analyze function parameters to determine requirements
- Generate function signatures in JSON format
- Create LLM-usable tools through the @tool decorator
"""

import inspect
import json
from typing import Callable, Any, get_origin, get_args

def python_type_to_json_schema_type(py_type: Any) -> dict:
    """
    Converts a Python type to its JSON Schema equivalent.
    
    Handles basic types, lists, dictionaries, tuples and unions (Union/Optional).
    Unknown types are handled by returning an empty schema that allows
    any value.
    
    Args:
        py_type (Any): The Python type to convert.
        
    Returns:
        dict: A dictionary with the corresponding JSON schema.
    """
    if py_type is None:
        return {"type": "null"}
    elif py_type is str:
        return {"type": "string"}
    elif py_type is int:
        return {"type": "integer"}
    elif py_type is float:
        return {"type": "number"} # JSON Schema uses "number" for integers and floats
    elif py_type is bool:
        return {"type": "boolean"}
    elif get_origin(py_type) is list:
        # If it's a list, we need the type of its elements
        args = get_args(py_type)
        item_type = args[0] if args else Any
        return {"type": "array", "items": python_type_to_json_schema_type(item_type)}
    elif get_origin(py_type) is dict:
        # For dict, we assume a generic object for now.
        return {"type": "object"}
    elif get_origin(py_type) is tuple:
        # For tuples, we also assume an array
        args = get_args(py_type)
        if not args:
            return {"type": "array"}
        # If the tuple is fixed (e.g., Tuple[str, int]), items can be defined
        # If it's Tuple[str, ...], it's an array of one type
        if len(args) == 2 and args[1] is Ellipsis: # type: Tuple[str, ...]
            return {"type": "array", "items": python_type_to_json_schema_type(args[0])}
        else:
            return {"type": "array", "items": [python_type_to_json_schema_type(arg) for arg in args]}
    elif get_origin(py_type) is Any:
        # If the type is 'Any', we assume it can be anything.
        return {} # JSON Schema allows an empty schema for any type
    # For Union (Optional[X] is Union[X, NoneType])
    elif get_origin(py_type) is type(None) or get_origin(py_type) is type(Ellipsis):
        # Handling NoneType or Ellipsis if they appear as base type.
        # Generally, NoneType is handled within Union
        return {}
    elif get_origin(py_type) is not None: # This captures Union, Optional, etc.
        # If it's a union, we can try to infer the possible types
        possible_types = [python_type_to_json_schema_type(arg) for arg in get_args(py_type)]
        # Filter empty or null types if they were already handled as part of Optional
        possible_types = [t for t in possible_types if t.get("type") != "null" and t != {}]
        if len(possible_types) == 1:
            return possible_types[0]
        elif len(possible_types) > 1:
            # If there are multiple possible types, use oneOf
            return {"oneOf": possible_types}
        else:
            return {} # Default case if cannot infer

    return {} # Unknown type, returns empty schema


def analyze_parameter_requirement(param: inspect.Parameter) -> tuple[bool, dict]:
    """
    Analyzes a function parameter to determine if it's required and its type information.
    
    Examines the parameter type (positional, keyword, *args, **kwargs) and its default value
    to determine if it should be marked as required in the JSON schema.
    
    Args:
        param (inspect.Parameter): The function parameter to analyze.
        
    Returns:
        tuple[bool, dict]: A tuple with:
            - bool: True if the parameter is required, False if optional
            - dict: Additional parameter information (type, description for *args/**kwargs)
    """
    param_info = {}
    is_required = False
    
    # Determine if required
    if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, 
                    inspect.Parameter.POSITIONAL_ONLY, 
                    inspect.Parameter.KEYWORD_ONLY):
        if param.default is inspect.Parameter.empty:
            # A parameter is required if it has no default value
            is_required = True
    elif param.kind == inspect.Parameter.VAR_POSITIONAL:
        # *args: array of inferred type items, not required
        param_info["type"] = "array"
        param_info["description"] = "Variable positional arguments"
        is_required = False
    elif param.kind == inspect.Parameter.VAR_KEYWORD:
        # **kwargs: free-type object, not required
        param_info["type"] = "object"
        param_info["description"] = "Variable keyword arguments"
        is_required = False
    
    return is_required, param_info


def get_function_signature(func: Callable) -> dict:
    """
    Generates a function signature in JSON Schema format compatible with LLMs.
    
    Analyzes the function to extract:
    - Function name
    - Docstring description
    - Parameters with their types and requirements
    - Identification of optional vs required parameters
    
    Args:
        func (Callable): The function to analyze.
        
    Returns:
        dict: A dictionary with the structure:
            {
                "name": str,  # Function name
                "description": str,  # Function docstring
                "parameters": {  # JSON schema of parameters
                    "type": "object",
                    "properties": {...},
                    "required": [...] (optional)
                }
            }
    """
    func_name = func.__name__
    func_description = inspect.getdoc(func)
    
    func_signature = inspect.signature(func)
    func_parameters = {
        "type": "object",
        "properties": {},
        "required": []
    }
    
    for name, param in func_signature.parameters.items():

        param_info = {}

        # Infer type using annotations
        if param.annotation is not inspect.Parameter.empty:
            inferred_type_schema = python_type_to_json_schema_type(param.annotation)
            param_info.update(inferred_type_schema)
        else:
            # Default type if no annotation
            param_info["type"] = "string"

        # Use the new function to determine if required
        is_required, additional_param_info = analyze_parameter_requirement(param)
        
        # Combine parameter information
        param_info.update(additional_param_info)
        
        # Add to required if applicable
        if is_required:
            func_parameters["required"].append(name)

        func_parameters["properties"][name] = param_info

        # If no required parameters, remove the 'required' key
        if not func_parameters["required"]:
            del func_parameters["required"]

    return {
        "name": func_name,
        "description": func_description,
        "parameters": func_parameters
    }

class Tool:
    """
    Represents a tool to be used by an LLM.
    Can be invoked as a function and can be serialized to JSON.
    
    Args:
        name (str): The tool name.
        func (Callable): The function to convert to a tool.
    """
    def __init__(self, name:str, func:Callable, func_signature:dict):
        self.name = name
        self.func = func
        self.func_signature = func_signature
        
    def __str__(self):
        return self.func_signature
    
    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

def tool(func:Callable) -> Tool:
    """
    Decorator that converts a function into an LLM tool.
    The tool can be invoked as a function and can be serialized to JSON.
    
    Args:
        func (Callable): The function to convert to a tool.
        
    Returns:
        Tool: A Tool instance representing the tool and containing its name,
            function and serialized signature.
    """
    def wrapper():
        func_signature = get_function_signature(func)
        return Tool(
            name=func_signature["name"],
            func=func,
            func_signature=json.dumps(func_signature)
        )
    return wrapper()
