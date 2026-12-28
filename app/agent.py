"""
The agent loop. Same pattern you learned: ask the model, run any tools it
requests, feed results back, repeat until it answers. max_steps is the brake.
"""
import json
import os
from openai import OpenAI
from . import tools

client = OpenAI(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key="ollama")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")

SYSTEM = (
    "You are the support assistant for Nimbus Store. Be concise and friendly.\n"
    "- For policy or general questions (returns, shipping, warranty, account, billing, "
    "hours), call search_knowledge_base and answer ONLY from the snippets it returns, "
    "mentioning the source.\n"
    "- For questions about a specific order, call get_order_status.\n"
    "- Create a support ticket ONLY when the user clearly wants to report a problem or "
    "reach a human, and only after you have their email and a short description.\n"
    "- If the answer is not in the knowledge base and is not an order or ticket action, "
    "say you don't have that information."
)


def chat(user_message, history=None, max_steps=6):
    messages = [{"role": "system", "content": SYSTEM}]
    messages += history or []
    messages.append({"role": "user", "content": user_message})

    for _ in range(max_steps):
        resp = client.chat.completions.create(
            model=CHAT_MODEL, messages=messages, tools=tools.TOOLS, temperature=0)
        msg = resp.choices[0].message

        if not msg.tool_calls:
            return {"answer": msg.content}

        messages.append(msg)
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            result = tools.TOOLS_IMPL[call.function.name](**args)
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result)})
    return {"answer": "I'm having trouble completing that. Please try rephrasing."}
