# production-agent service image: worker + CLI, infra extras included.
# The same image runs every role (worker / enqueue / mcp / chat) — the
# command decides. State lives in Postgres/Redis, not in the container.
FROM python:3.12-slim

WORKDIR /app

# Install deps first for layer caching; source changes don't bust this.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[infra]"

# Workspace the agent's file tools are confined to.
RUN mkdir -p /workspace
WORKDIR /workspace

# Non-root: the shell tool runs commands; don't hand it root.
RUN useradd --create-home agent && chown -R agent:agent /workspace
USER agent

ENTRYPOINT ["python", "-m", "prod_agent"]
CMD ["worker"]
