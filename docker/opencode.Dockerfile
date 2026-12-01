# opencode harness: connects to the tool server over MCP (remote, HTTP).
FROM node:22-slim
ARG OPENCODE_VERSION=1.18.9
RUN npm install -g opencode-ai@${OPENCODE_VERSION} && useradd -m -u 1001 agent
COPY harness/AGENTS.md /workspace/AGENTS.md
COPY harness/opencode/opencode.json /workspace/opencode.json
COPY harness/opencode/agent /workspace/.opencode/agent
COPY skills /workspace/.opencode/skill
RUN chown -R agent /workspace
USER agent
WORKDIR /workspace
ENTRYPOINT ["opencode"]
