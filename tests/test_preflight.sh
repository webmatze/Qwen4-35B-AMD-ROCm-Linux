#!/usr/bin/env bash
# Tests for linux/preflight.sh. Run: bash tests/test_preflight.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=../linux/preflight.sh
. "$HERE/linux/preflight.sh"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
fail=0
ok()  { echo "ok   - $1"; }
bad() { echo "FAIL - $1"; fail=1; }

# --- _free_gib: a translated label must not break it ------------------------
mkdir -p "$T/bin"
cat > "$T/bin/free" <<'F'
#!/usr/bin/env bash
echo "               total        usado       livre"
echo "Mem.:             62          10          40          1          11          50"
echo "Swap:              0           0           0"
F
chmod +x "$T/bin/free"
got="$(PATH="$T/bin:$PATH" _free_gib 2)"
[ "$got" = 62 ] && ok "_free_gib reads a translated Mem row (total)" || bad "_free_gib total: '$got'"
got="$(PATH="$T/bin:$PATH" _free_gib 7)"
[ "$got" = 50 ] && ok "_free_gib reads a translated Mem row (available)" || bad "_free_gib available: '$got'"

exit $fail
