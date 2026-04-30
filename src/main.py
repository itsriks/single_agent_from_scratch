
from LLMwrapper import Agent, LLMClient
import re 
import math
import datetime
import argparse
from tools import Tool
import os



def calculator(expression: str) -> dict:
    """Safely evaluate a math expression."""
    allowed = set("0123456789+-*/()., eE%")
    if not all(c in allowed for c in expression.replace("**", "").replace("sqrt", "").replace("pi", "")):
        return {"error": "Unsafe expression"}
    safe_globals = {"__builtins__": {}, "sqrt": math.sqrt, "pi": math.pi, "abs": abs}
    result = eval(expression, safe_globals)  # noqa: S307
    return {"result": result, "expression": expression}


def get_current_time() -> dict:
    now = datetime.datetime.now()
    return {
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
    }


def word_count(text: str) -> dict:
    words = text.strip().split()
    return {
        "word_count": len(words),
        "character_count": len(text),
        "character_count_no_spaces": len(text.replace(" ", "")),
    }


def reverse_string(text: str) -> dict:
    return {"reversed": text[::-1], "original": text}


def is_palindrome(text: str) -> dict:
    cleaned = re.sub(r"[^a-z0-9]", "", text.lower())
    return {"is_palindrome": cleaned == cleaned[::-1], "text": text}



# Register tools
TOOLS: list[Tool] = [
    Tool(
        name="calculator",
        description="Evaluate a mathematical expression (supports +,-,*,/,**,sqrt,pi)",
        fn=calculator,
        params={"expression": "math expression as a string, e.g. '2 ** 10 + sqrt(16)'"},
    ),
    Tool(
        name="get_current_time",
        description="Return the current date, time, and weekday",
        fn=get_current_time,
        params={},
    ),
    Tool(
        name="word_count",
        description="Count words and characters in a given text",
        fn=word_count,
        params={"text": "the text to analyse"},
    ),
    Tool(
        name="reverse_string",
        description="Reverse a string",
        fn=reverse_string,
        params={"text": "the string to reverse"},
    ),
    Tool(
        name="is_palindrome",
        description="Check whether a word or phrase is a palindrome",
        fn=is_palindrome,
        params={"text": "the word or phrase to check"},
    ),
]



def interactive_loop(agent: Agent):
    print("\n🤖  AI Agent ready. Type 'quit' to exit.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        agent.run(query)
        print()


# ──────────────────────────────────────────────
# 5. ENTRY POINT
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run the AI Agent")
    parser.add_argument("--query", "-q", type=str, default=None,
                        help="Single query to run (omit for interactive mode)")
    parser.add_argument("--model", type=str, default="nvidia_nim/mistralai/mistral-large-3-675b-instruct-2512",
                        help="Model to use (default: NVIDIA NIM Mistral)")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress step-by-step trace output")
    args = parser.parse_args()

    llm = LLMClient(model=args.model)
    agent = Agent(tools=TOOLS, llm=llm, verbose=not args.quiet)

    if args.query:
        result = agent.run(args.query)
        print(result)
    else:
        interactive_loop(agent)


if __name__ == "__main__":
    main()