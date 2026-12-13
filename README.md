---
title: Architectai Mcp
emoji: 🏛️
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 6.0.1
app_file: app.py
pinned: false
license: mit
---
# ArchitectAI

**Visual architecture analysis for Python projects, as a Gradio app and an MCP server.**

ArchitectAI reads Python source code, builds a model of it from the abstract syntax tree (AST), and turns that model into UML diagrams (class, use case and sequence diagrams) rendered with PlantUML. It also detects common design patterns, and can use an LLM to propose refactorings and check them in an isolated Modal sandbox.

It was built for the Hugging Face × Anthropic MCP hackathon.

The goal is to make an unfamiliar or AI-generated codebase easier to understand before changing it: upload a project as a ZIP, see its structure, then decide where a change belongs.

## Features

| Feature | How it works |
|---|---|
| Class diagrams | An `ast` visitor extracts classes, attributes, methods and relations; a deterministic converter writes PlantUML. An optional LLM pass fills in missing type hints. |
| Multi-module diagrams | Large projects are split into one diagram per module instead of one unreadable graph. |
| Use case diagrams | Actors and use cases are inferred from classes and public methods, grouped by module. |
| Sequence diagrams | Call flows are traced from a chosen entry point, method by method. |
| Design pattern detection | AST rules detect Singleton, Factory, Strategy, Observer, Builder and Adapter, and flag code where one of them could help. An LLM can add explanations and before/after diagrams. |
| Refactoring proposals | An LLM proposes architecture changes for a whole project or a single file. |
| Safe refactoring | In a Modal sandbox, the code is refactored by the LLM, then syntax-checked and run against the tests you provide, before the result is returned. |
| Multiple LLM providers | OpenAI, SambaNova, Nebius and Gemini behind one factory, with fallback to another provider when one is unavailable. |
| MCP server | The same analysis is exposed as MCP tools, so an MCP client (for example Claude Desktop) can call it directly. |

## Project structure

```
app.py               Gradio interface (6 tabs: single file, project map, use cases,
                     sequences, AI proposal, safe refactoring)
server.py            FastMCP server exposing the analysis as MCP tools
agent.py             Entry point that starts the FastMCP server
mcp_server.py        Alternative MCP server built on the low-level mcp SDK
create_demos.py      Generates the two demo projects (demo_*.zip)
core/
  llm_providers.py   One provider class per LLM backend
  llm_factory.py     Factory and helper functions to create LLM clients
  settings.py        Settings loaded from environment variables or .env
services/
  architecture_service.py   AST model and PlantUML class diagrams
  pattern_detector.py       Design pattern detection and recommendations
  usecase_service.py        Use case diagrams
  sequence_service.py       Sequence diagrams
  project_service.py        Whole-project analysis
  refactoring_service.py    LLM refactoring proposals
  modal_executor.py         Refactor-and-test runs in a Modal sandbox
tests/               pytest test suite (LLM calls are mocked)
```

## Getting started

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

Set the key for at least one LLM provider, in the environment or in a `.env` file:

```bash
OPENAI_API_KEY=...
# or
SAMBANOVA_API_KEY=...
SAMBANOVA_ENDPOINT=...
# or
NEBIUS_API_KEY=...
NEBIUS_ENDPOINT=...
# or
GEMINI_API_KEY=...
```

The LLM is used for type enrichment, pattern explanations and refactoring. Safe refactoring also needs a Modal account (`modal setup`).

### Run the web app

```bash
python app.py
```

The app listens on port 7860 by default (or `$PORT`). Two demo projects, `demo_ecommerce.zip` and `demo_fastapi.zip`, are offered as examples in the interface.

### Run the MCP server

```bash
fastmcp run agent.py --transport sse --port 8080
```

The `Dockerfile` builds an image that runs this server.

## Tests

```bash
pytest
```

The tests cover the AST analysis, diagram generation, pattern detection, the LLM provider factory and an end-to-end project analysis. LLM calls are mocked, so no API key is needed to run them.

## Limitations

- Only Python source code is analysed.
- Diagrams are rendered by the public PlantUML server, so class and method names are sent to it.
- Pattern detection is rule-based: it can miss unusual implementations and report false positives.
- Sequence diagrams come from static analysis, so calls resolved only at runtime may be missing.

## License

MIT
