# CodeAgent API + CLI. Build: docker build -t codeagent .  Run: docker run -p 8000:8000 -e GEMINI_API_KEY=... codeagent
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY codeagent ./codeagent
RUN pip install --no-cache-dir ".[anthropic,mcp]"
RUN useradd --create-home agent
USER agent
ENV CODEAGENT_CACHE=/home/agent/.codeagent EMBEDDER=none ALLOW_LOCAL_PATHS=0 MAX_CACHED_REPOS=50
EXPOSE 8000
CMD ["codeagent", "serve", "--host", "0.0.0.0", "--port", "8000"]
