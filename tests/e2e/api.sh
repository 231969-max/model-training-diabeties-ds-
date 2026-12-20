#!/usr/bin/env bash
# End-to-end checks of the running containers. Usage: tests/e2e/api.sh [frontend_url] [backend_url]
set -euo pipefail
ui=${1:-http://localhost:4200}
api=${2:-http://localhost:5000}
failed=0

check() { # name, expected text, command...
  local name=$1 expected=$2 out
  shift 2
  out=$("$@" 2>&1) || true
  if grep -qF -- "$expected" <<<"$out"; then
    echo "ok    $name"
  else
    echo "FAIL  $name: expected '$expected', got: ${out:0:300}"
    failed=1
  fi
}
# shellcheck disable=SC2329  # called through check
post() { curl -sS -X POST -H 'Content-Type: application/json' -d "$2" "$1"; }

check "dashboard is served"              '<app-root'                      curl -fsS "$ui/"
check "health through the proxy"         '"models_loaded":true'           curl -fsS "$ui/api/health"
check "backend runs on PHP"              '"runtime":"PHP'                 curl -fsS "$api/api/health"
check "prediction, diabetic profile"     '"prediction":1'                 post "$ui/api/predict" '{"hba1c": 8.8}'
check "triage asks for the missing test" '"test":"hba1c"'                 post "$ui/api/triage" '{"age": 52, "bmi": 29, "glucose_fasting": 110}'
check "bad input is rejected"            '"success":false'                post "$ui/api/triage" '{"hba1c": 99}'
check "triage page is served"            'Triage with incomplete lab'     curl -fsS "$ui/triage"
check "CORS allows the dashboard"        'Access-Control-Allow-Origin: http://localhost:4200' \
  curl -fsS -o /dev/null -D - -X OPTIONS -H 'Origin: http://localhost:4200' "$api/api/predict"
headers=$(curl -fsS -o /dev/null -D - -H 'Origin: https://evil.example' "$api/api/health")
if grep -qi '^access-control-allow-origin' <<<"$headers"; then
  echo "FAIL  CORS blocks unknown origins"
  failed=1
else
  echo "ok    CORS blocks unknown origins"
fi
exit $failed
