#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp="$(mktemp "${TMPDIR:-/tmp}/swoosh-test.XXXXXX")"
trap 'rm -f "$tmp"' EXIT HUP INT TERM
python3 tools/build.py --output "$tmp"
node tests/stand.test.js "$tmp"
