#!/bin/sh
# Entry point for the pi harness container.
#  - Renders ~/.pi/agent/models.json from LLM_BASE_URL / LLM_MODEL (pi reads the key from LLM_API_KEY).
#  - With MAT_LOCAL_SERVER=1, starts the tool server in this container (eval: one incident per container);
#    otherwise pi talks to the shared server at MAT_URL (compose: http://tools:8000/mcp).
set -e
mkdir -p "$HOME/.pi/agent"
sed -e "s#\${LLM_BASE_URL}#${LLM_BASE_URL}#" -e "s#\${LLM_MODEL}#${LLM_MODEL}#" \
    /etc/pi/models.template.json > "$HOME/.pi/agent/models.json"

if [ "${MAT_LOCAL_SERVER:-0}" = "1" ]; then
    export MAT_URL="http://127.0.0.1:8000/mcp"
    # restart the server if a tool call kills it, so one bad call does not fail the rest of the case
    (while true; do mat-mcp --http --host 127.0.0.1 --port 8000 >> /tmp/mat-server.log 2>&1 || true; sleep 1; done) &
    i=0
    until python3 -c "import socket; socket.create_connection(('127.0.0.1', 8000), 1)" 2>/dev/null; do
        i=$((i + 1)); [ "$i" -gt 60 ] && { echo "tool server did not start" >&2; cat /tmp/mat-server.log >&2; exit 1; }
        sleep 0.5
    done
fi

exec pi --provider llm --model "$LLM_MODEL" "$@"
