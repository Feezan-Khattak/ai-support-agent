"""
Quick way to test the agent without the web server.
Run from the repo root:  python demo.py
Watch which tool the agent picks for each message.
"""
from app import rag, agent

rag.index_documents()

conversation = [
    "What is your return policy?",                 # -> search_knowledge_base
    "What's the status of order A123?",            # -> get_order_status
    "Do you sell life insurance?",                 # -> knowledge base has nothing -> says so
    "I got a damaged chair and want to report it. My email is customer@example.com",  # -> create_support_ticket
]

for msg in conversation:
    print("\nUSER :", msg)
    print("AGENT:", agent.chat(msg)["answer"])
