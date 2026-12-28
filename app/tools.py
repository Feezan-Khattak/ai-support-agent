"""
The agent's TOOLS. Each one was chosen by the scoping method:
  - What do customers ask?  -> policy questions, order questions, problem reports
  - What data/action does each need that the LLM doesn't have?

  "What's your return policy?"   -> needs company docs   -> search_knowledge_base (READ / RAG)
  "Where's my order A123?"       -> needs live order data -> get_order_status    (READ)
  "I want to report a problem"   -> needs to DO something -> create_support_ticket (ACTION)

Three real needs -> three tools. No more.
"""
from . import rag

# --- fake 'systems' the business already has (in a real app: a DB / CRM / API) ---
ORDERS = {
    "A123": {"total": 90, "status": "shipped", "eta": "2 days"},
    "B456": {"total": 220, "status": "processing", "eta": "5 days"},
}
TICKETS = []  # stands in for a ticketing system


# --- READ tool: company knowledge (RAG) ---
def search_knowledge_base(query):
    hits = rag.search(query, k=3)
    if not hits:
        return {"snippets": "No relevant information found in the documents."}
    return {"snippets": "\n".join(f"[{h['source']} p.{h['page']}] {h['text']}" for h in hits)}


# --- READ tool: live order data ---
def get_order_status(order_id):
    return ORDERS.get(order_id, {"error": "order not found"})


# --- ACTION tool: create a support ticket ---
def create_support_ticket(email, issue):
    tid = f"T{1000 + len(TICKETS) + 1}"
    TICKETS.append({"id": tid, "email": email, "issue": issue})
    return {"ticket_id": tid, "status": "created"}


TOOLS_IMPL = {
    "search_knowledge_base": search_knowledge_base,
    "get_order_status": get_order_status,
    "create_support_ticket": create_support_ticket,
}

# --- descriptions the model reads to decide which tool to use ---
TOOLS = [
    {"type": "function", "function": {
        "name": "search_knowledge_base",
        "description": "Search the company's policy and help documents (returns, shipping, "
                       "warranty, account, billing, support hours). Use for any general or "
                       "policy question.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Look up a specific order by its id. Returns total, status and ETA.",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "create_support_ticket",
        "description": "Create a support ticket for a human agent. Only call this when the "
                       "user explicitly wants to report a problem or needs human help, and "
                       "only after you have their email and a short description of the issue.",
        "parameters": {"type": "object",
                       "properties": {"email": {"type": "string"},
                                      "issue": {"type": "string"}},
                       "required": ["email", "issue"]}}},
]
