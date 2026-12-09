# Source this to point every harness (pi, opencode, Inspect via openai-api/llm/<model>) at one
# OpenAI-compatible provider from providers/<name>.json. .env holds only the API keys.
#
#   . scripts/provider_env.sh                      # kit, its default model (Mistral Small 4)
#   . scripts/provider_env.sh saia mistral-large-4-1t-a52b
#   . scripts/provider_env.sh blablador alias-fast
#
# Without arguments it uses $PROVIDER / $PROVIDER_MODEL if set. Exports LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
_root=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
set -a; [ -f "$_root/.env" ] && . "$_root/.env"; set +a
_prov=${1:-${PROVIDER:-kit}}
_model=${2:-${PROVIDER_MODEL:-}}
_json="$_root/providers/$_prov.json"
if [ ! -f "$_json" ]; then
  echo "no provider $_prov; have: $(ls "$_root/providers" | sed 's/\.json$//' | tr '\n' ' ')" >&2
  return 1 2>/dev/null || exit 1
fi
eval "$(python3 - "$_json" "$_model" <<'PY'
import json, shlex, sys
p = json.load(open(sys.argv[1]))
model = sys.argv[2] or p["default_model"]
ids = [m["id"] for m in p["models"]]
if model not in ids:
    print(f"echo {shlex.quote(f'note: {model} is not in the provider list ({chr(44).join(ids)})')} >&2")
print(f"LLM_BASE_URL={shlex.quote(p['base_url'])}")
print(f"LLM_API_KEY=\"${{{p['api_key_env']}:-}}\"")
print(f"LLM_MODEL={shlex.quote(model)}")
print(f"_keyvar={shlex.quote(p['api_key_env'])}")
PY
)"
[ -z "$LLM_API_KEY" ] && echo "warning: $_keyvar is empty; add it to .env" >&2
export LLM_BASE_URL LLM_API_KEY LLM_MODEL
echo "LLM: $LLM_MODEL at $LLM_BASE_URL ($_prov)" >&2
