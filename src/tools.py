

from typing import Any, Callable

class Tool:
    """Represents a single callable tool the agent can use."""

    def __init__(self, name: str, description: str, fn: Callable, params: dict):
        self.name = name
        self.description = description
        self.fn = fn
        self.params = params  # {param_name: description}

    def run(self, args: dict) -> dict:
        try:
            return self.fn(**args)
        except Exception as e:
            return {"error": str(e)}

    def schema(self) -> str:
        param_str = ", ".join(f"{k}: {v}" for k, v in self.params.items())
        return f"  - {self.name}({param_str}): {self.description}"
