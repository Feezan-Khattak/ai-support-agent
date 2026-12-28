# Nimbus AI Support Agent

An **AI support agent** that handles customer questions end to end: it answers
policy questions from company documents (RAG), looks up live order data, and
files support tickets — deciding on its own which action each message needs.

Runs **fully local** on [Ollama](https://ollama.com). No API keys.

---

## What makes this an *agent* (not just a chatbot)

A chatbot answers from text. This agent runs a **reasoning loop with tools** — for
each message it decides whether to search the docs, look up an order, file a
ticket, or just reply:

```
user message ─▶ LLM ─▶ needs a tool?
                         ├─ search_knowledge_base(query)   → company policy (RAG)
                         ├─ get_order_status(order_id)     → live order data
                         └─ create_support_ticket(email, issue) → files a ticket
                       ↑        │
                       └── result fed back, loop ──┘
                 ─▶ no tool needed → final answer
```

## How the tools were chosen

The tool set wasn't guessed — it was scoped from the business:

| Customer need              | What it requires the LLM lacks | Tool                     |
|----------------------------|--------------------------------|--------------------------|
| "What's your return policy?" | company documents            | `search_knowledge_base` (read / RAG) |
| "Where's my order A123?"     | live order data              | `get_order_status` (read) |
| "I want to report a problem" | an action in a system        | `create_support_ticket` (action) |

Three real needs → three tools. Read tools are safe; the one **action** tool is
guarded (the agent only files a ticket after it has the user's email and a
description).

## Tech stack

FastAPI · Ollama (`llama3.2:3b` + `nomic-embed-text`) · ChromaDB · pypdf.
Grounded RAG answers with citations, tool-calling agent loop with a `max_steps` safety cap.

## Setup

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
pip install -r requirements.txt
```
Put your PDFs in `data/` (a sample is included).

## Try it

Without the server:
```bash
python demo.py
```
As an API:
```bash
uvicorn app.main:app --reload
# then open http://localhost:8000/docs  and POST to /chat
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message":"How long does shipping take?"}'
```

## Notes / next steps

- `ORDERS` and `TICKETS` are in-memory stand-ins for a real database / ticketing API.
- Tool-calling is more reliable on a larger model — set `CHAT_MODEL=llama3.1:8b`.
- Possible extensions: conversation memory, authentication, streaming responses,
  a table-aware PDF parser.
