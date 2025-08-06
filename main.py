import os
import json

from dotenv import load_dotenv
from openai import OpenAI
from serpapi import Client

load_dotenv()

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

if OPENAI_API_KEY is None or OPENAI_API_KEY == "":
    raise "OPENAI_API_KEY must be set!"

SERPAPI_KEY = os.environ["SERPAPI_KEY"]

if SERPAPI_KEY is None or SERPAPI_KEY == "":
    raise "SERPAPI_KEY must be set!"

client = OpenAI(api_key=OPENAI_API_KEY)
search_client = Client(api_key=SERPAPI_KEY)


def get_temperature(location):
    print("TOOL CALL: Get Temperature")
    print(f"TOOL INPUT: {location}")
    return f"Temperature for {location}: 29.5°C"


def convert_temperature(value, unit):
    print("TOOL CALL: Convert Temperature")
    print(f"TOOL INPUT: Value={value}, Unit={unit}")
    try:
        val = float(value)
        if unit.upper() == "C":
            converted_value = (val * 9 / 5) + 32
            return f"{value}°C is {converted_value:.1f}°F"
        elif unit.upper() == "F":
            converted_value = (val - 32) * 5 / 9
            return f"{value}°F is {converted_value:.1f}°C"
        else:
            return "Invalid unit. Please specify 'C' for Celsius or 'F' for Fahrenheit."
    except ValueError:
        return "Invalid temperature value provided."


def search_web(search_term):
    print("TOOL CALL: Search Web")
    print(f"TOOL INPUT: {search_term}")
    params = {
        "engine": "google",
        "q": search_term,
        "hl": "en",
        "gl": "us",
        "google_domain": "google.com",
        "api_key": SERPAPI_KEY,
        "num": "10",
    }

    result = search_client.search(**params)
    return json.dumps(result.as_dict()["organic_results"])


def get_ai_response(user_prompt, history):
    tools = [
        {
            "type": "function",
            "name": "get_temperature",
            "description": "Get the temperature for a specified location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Name of the place you want to get the temperature for.",
                    }
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "convert_temperature",
            "description": "Convert temperature between Celsius and Fahrenheit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "The temperature value to convert.",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["C", "F"],
                        "description": "The unit of the input temperature ('C' for Celsius, 'F' for Fahrenheit).",
                    },
                },
                "required": ["value", "unit"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "search_web",
            "description": "Search the web for a specified search term.",
            "parameters": {
                "type": "object",
                "properties": {
                    "search_term": {
                        "type": "string",
                        "description": "The search term you want to search the web for.",
                    }
                },
                "required": ["search_term"],
                "additionalProperties": False,
            },
        },
    ]

    response = client.responses.create(
        model="gpt-4o-mini",
        instructions="You are a helpful and friendly assistant. Use tools if needed but let the user know if you can't help with a certain request.",
        input=history,
        tools=tools,
    )

    output = response.output[0]

    if output.type == "function_call":
        tool_name = output.name
        tool_result = "Tool use failed or yielded no result."

        if tool_name == "get_temperature":
            location = json.loads(output.arguments)["location"]
            tool_result = get_temperature(location)

        if tool_name == "search_web":
            search_term = json.loads(output.arguments)["search_term"]
            tool_result = search_web(search_term)

        if tool_name == "convert_temperature":
            args = json.loads(output.arguments)
            value = args.get("value")
            unit = args.get("unit")
            if value is not None and unit:
                tool_result = convert_temperature(value, unit)
            else:
                tool_result = "Missing value or unit for temperature conversion."

        history.append(
            {
                "role": "assistant",
                "content": f"Tool call: {tool_name}. Result: {tool_result}.",
            }
        )

        history.append({
            "role": "user",
            "content": f"Based on the chat history, which may include tool calls & results, please answer this question / prompt: {user_prompt}",
        })

        return get_ai_response(user_prompt, history)

    return response.output_text


def main():
    chat_history = []

    while True:
        user_input = input("Your question: ")
        if user_input == "":
            break
        chat_history.append({"role": "user", "content": user_input})
        ai_response = get_ai_response(user_input, chat_history)
        chat_history.append({"role": "assistant", "content": ai_response})
        print(ai_response)
        print("Do you have any other questions?")

    print("Goodbye!")


if __name__ == "__main__":
    main()
