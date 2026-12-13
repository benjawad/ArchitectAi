# ArchitectAI MCP server image.
# Runs the FastMCP server defined in server.py (via agent.py) over SSE.

FROM python:3.10-slim

# Java and Graphviz are needed to render PlantUML diagrams locally.
RUN apt-get update && apt-get install -y default-jre graphviz git && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["fastmcp", "run", "agent.py", "--transport", "sse", "--port", "8080"]
