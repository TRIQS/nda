#!/bin/sh
# post-comment.sh <name> <body-file> [--edit-only]: post <body-file> as the PR's <name> comment, editing it on
# later runs. With --edit-only a PR without that comment gets none.
set -eu
R=TRIQS/nda
marker="<!-- nda benchmarks: $1 -->"  # invisible on GitHub; tells our two comments apart

# Not piped into tail: set -e sees only the last command of a pipeline.
ids=$(gh api "repos/$R/issues/$CHANGE_ID/comments" --paginate \
  --jq ".[] | select(.body | startswith(\"$marker\")) | .id")
id=$(printf '%s\n' "$ids" | tail -n 1)
if [ -n "$id" ]; then method=PATCH path=issues/comments/$id
elif [ "${3:-}" = --edit-only ]; then exit 0
else method=POST path=issues/$CHANGE_ID/comments; fi
{ echo "$marker"; cat "$2"; } | gh api -X "$method" "repos/$R/$path" -F body=@- > /dev/null
