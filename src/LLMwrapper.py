
import json
import re 
from tools import Tool

class LLMClient:
    """Thin wrapper around LiteLLM API."""

    def __init__(self, model: str = "nvidia_nim/mistralai/mistral-large-3-675b-instruct-2512"):
        try:
            import litellm
        except ImportError:
            raise SystemExit("Please run: pip install litellm")
        self.model = model
        self.max_tokens = 2048
        self.temperature = 0.15
        self.top_p = 1.0
        self.frequency_penalty = 0.0
        self.presence_penalty = 0.0

    def complete(self, messages: list[dict], system: str) -> str:
        import litellm
        response = litellm.completion(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            drop_params=True,
        )
        return response.choices[0].message.content


# ──────────────────────────────────────────────
# 3. AGENT  (ReAct loop)
# ──────────────────────────────────────────────

class Agent:
    """
    ReAct agent: Reason → Act → Observe, repeat until a final answer.

    The LLM signals a tool call with the exact token:
        TOOL_CALL: {"tool": "<name>", "args": {<key>: <value>}}

    Everything else is treated as the final answer.
    """

    TOOL_CALL_PATTERN = re.compile(r"TOOL_CALL:\s*(\{.*\})", re.DOTALL)

    def __init__(self, tools: list[Tool], llm: LLMClient, max_iterations: int = 8, verbose: bool = True):
        self.tools = {t.name: t for t in tools}
        self.llm = llm
        self.max_iterations = max_iterations
        self.verbose = verbose

    # ── system prompt ──────────────────────────

    def _build_system_prompt(self) -> str:
        tool_docs = "\n".join(t.schema() for t in self.tools.values())
        return f"""You are a helpful AI agent with access to tools.

## Available Tools
{tool_docs} this is the tool docs

## How to use a tool
When you need a tool emit EXACTLY this on its own line — nothing else before or after on that line:

TOOL_CALL: {{"tool": "<tool_name>", "args": {{"<param>": "<value>"}}}}

After you see a TOOL_RESULT, continue reasoning.
When you have enough information, give your final answer as plain text (no TOOL_CALL).
Be concise and accurate."""

    # ── helpers ────────────────────────────────

    def _log(self, tag: str, msg: str, color: str = ""):
        RESET = "\033[0m"
        colors = {"cyan": "\033[96m", "yellow": "\033[93m",
                  "green": "\033[92m", "red": "\033[91m", "bold": "\033[1m"}
        prefix = colors.get(color, "") + f"[{tag}]" + RESET
        print(f"{prefix} {msg}")

    def _parse_tool_call(self, text: str) -> dict | None:
        match = self.TOOL_CALL_PATTERN.search(text)
        if not match:
            return None
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None

    # ── main loop ──────────────────────────────

    def run(self, user_query: str) -> str:
        if self.verbose:
            print("\n" + "═" * 60)
            self._log("USER", user_query, "bold")
            print("═" * 60)

        messages = [{"role": "user", "content": user_query}]
        system = self._build_system_prompt()

        for iteration in range(1, self.max_iterations + 1):
            if self.verbose:
                self._log(f"ITER {iteration}", "Calling LLM…", "cyan")

            assistant_text = self.llm.complete(messages, system)
            messages.append({"role": "assistant", "content": assistant_text})

            tool_call = self._parse_tool_call(assistant_text)

            # ── No tool call → final answer ──
            if tool_call is None:
                if self.verbose:
                    self._log("ANSWER", assistant_text, "green")
                return assistant_text

            # ── Tool call ──
            tool_name = tool_call.get("tool", "")
            tool_args = tool_call.get("args", {})

            if self.verbose:
                self._log("CALL", f"{tool_name}({json.dumps(tool_args)})", "yellow")

            if tool_name not in self.tools:
                result = {"error": f"Unknown tool '{tool_name}'"}
                if self.verbose:
                    self._log("ERROR", str(result), "red")
            else:
                result = self.tools[tool_name].run(tool_args)
                if self.verbose:
                    self._log("RESULT", json.dumps(result), "cyan")

            # Feed result back to the LLM as a user message
            messages.append({
                "role": "user",
                "content": f"TOOL_RESULT: {json.dumps(result)}",
            })

        error_msg = "Agent reached maximum iterations without a final answer."
        if self.verbose:
            self._log("ERROR", error_msg, "red")
        return error_msg
