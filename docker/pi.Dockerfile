# pi harness. pi has no MCP by design, so it reaches the tool server through
# the `mat call` CLI (an MCP client) described in the time-series-tools skill.
# The image also contains the tool server itself (light: classical models), so the
# eval can run one self-contained container per incident (MAT_LOCAL_SERVER=1).
FROM node:22-slim
ARG PI_VERSION=0.73.1
COPY --from=ghcr.io/astral-sh/uv:0.7.9 /uv /usr/local/bin/uv
RUN npm install -g @mariozechner/pi-coding-agent@${PI_VERSION} \
    && apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1001 agent

ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH UV_PYTHON_DOWNLOADS=automatic \
    UV_PYTHON_INSTALL_DIR=/opt/python MAT_DATA_DIR=/data MAT_RESULTS_DIR=/tmp/results
WORKDIR /app
COPY pyproject.toml uv.lock* README.md ./
RUN uv sync --no-dev --no-install-project
COPY src ./src
RUN uv sync --no-dev && chmod -R a+rX /opt/python /opt/venv

COPY harness/AGENTS.md /workspace/AGENTS.md
COPY skills /workspace/.pi/skills
COPY harness/pi/models.json /etc/pi/models.template.json
COPY docker/pi-entry.sh /usr/local/bin/pi-entry
RUN chmod +x /usr/local/bin/pi-entry && mkdir -p /data && chown -R agent /workspace
USER agent
WORKDIR /workspace
ENTRYPOINT ["pi-entry"]
