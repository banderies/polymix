#!/bin/sh
# Shrink target/ to what fast rebuilds need. Cargo never deletes old build outputs, and on macOS
# a build with debug info (release and dist have `debug = 1`) also keeps the object files its
# binary was linked from, since backtraces read their line numbers from them, under new names on
# every rebuild; each test binary has its own set. That way target/ reached 55 GB.
# For every profile this keeps the newest binary of each test, example and bin target, and the
# object files that a kept binary or the installed app still uses, and deletes the rest.
# Compiled dependencies and cargo's fingerprints stay, so the next build is as fast as before.
#   scripts/prune_target.sh        (make_app.sh runs it after its build)
set -e
cd "$(dirname "$0")/.."
T=$(cd "${CARGO_TARGET_DIR:-target}" && pwd)
APPS="/Applications/Polymix.app/Contents/MacOS/polymix dist/Polymix.app/Contents/MacOS/polymix"
before=$(du -sk "$T" | cut -f1)
LIST=$(mktemp)
KEEP=$(mktemp)
trap 'rm -f "$LIST" "$KEEP"' EXIT

for P in "$T"/*/; do
  P=${P%/}
  [ -d "$P/.fingerprint" ] || continue

  # Older builds of each target: cargo's fingerprint folder of the same hash names the package
  # and the kind of unit (bin-polymix, test-bin-polymix, test-integration-test-perf, ...).
  : > "$LIST"
  for f in "$P"/deps/*-???????????????? "$P"/examples/*-????????????????; do
    [ -f "$f" ] && [ -x "$f" ] || continue
    h=${f##*-}
    fp=$(ls -d "$P"/.fingerprint/*-"$h" 2>/dev/null | head -1)
    [ -n "$fp" ] || continue
    kind=$(ls "$fp" | grep -E '^(bin|test|example|bench)-' | grep -v '\.json$' | head -1)
    [ -n "$kind" ] || continue
    pkg=${fp##*/}
    printf '%s/%s\t%s\t%s\n' "${pkg%-$h}" "$kind" "$(stat -f %m "$f")" "$f" >> "$LIST"
  done
  sort -t "$(printf '\t')" -k1,1 -k2,2nr "$LIST" |
    awk -F '\t' 'seen[$1]++ { print $3; print $3 ".d"; print $3 ".dSYM" }' | tr '\n' '\0' |
    xargs -0 rm -rf

  # Object files no kept binary uses. Ones from the last hour stay: a build may be linking them.
  for f in "$P"/* "$P"/deps/* "$P"/examples/* $APPS; do
    case $f in *.o) continue ;; esac
    [ -f "$f" ] && [ -x "$f" ] || continue
    nm -ap "$f" 2>/dev/null | awk '/ OSO /{ sub(/^.* OSO /, ""); n = split($0, p, "/"); print p[n] }'
  done | sort -u > "$KEEP"
  find "$P/deps" "$P/examples" -maxdepth 1 -name '*.rcgu.o' -mmin +60 2>/dev/null |
    awk -v keep="$KEEP" 'BEGIN { while ((getline l < keep) > 0) k[l] = 1 }
      { n = split($0, p, "/"); if (!(p[n] in k)) print }' | tr '\n' '\0' | xargs -0 rm -f
done

after=$(du -sk "$T" | cut -f1)
echo "target/: $((before / 1048576)) GB -> $((after / 1048576)) GB"
