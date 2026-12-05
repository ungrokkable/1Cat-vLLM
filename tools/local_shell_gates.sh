#!/usr/bin/env bash
# Runs the shell self-tests locally, under WSL bash.
#
# The .sh files are authored on Windows, so they arrive with CRLF endings, which
# bash reads as part of every token ("$'\r': command not found"). The server copy
# is sed-cleaned at upload time; locally, copy to a temp dir and strip the
# carriage returns there rather than rewriting the sources.
set -u
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for f in *.sh *.py; do
    tr -d '\r' < "$f" > "$tmp/$f"
done
chmod +x "$tmp"/*.sh
cd "$tmp" || exit 1
fail=0
for t in test_install_codebook.sh test_variants.sh; do
    echo "=== $t"
    bash "./$t" || fail=1
done
echo
[ "$fail" = 0 ] && echo "LOCAL SHELL GATES: PASS" || echo "LOCAL SHELL GATES: FAIL"
exit "$fail"
