#!/usr/bin/env bash
# Verify a Doculo checkout is complete and working.
#
# Structural checks (fast, no model needed) run first, then the behavioural
# ones. Intended for a judge on a clean clone as much as for development.
#
#   bash scripts/verify.sh              # everything
#   bash scripts/verify.sh --fast       # skip the model-dependent checks
#   PYTHON=.venv/bin/python bash scripts/verify.sh

set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python3}"
FAST=0
[[ "${1:-}" == "--fast" ]] && FAST=1

pass=0; fail=0
ok()   { printf '  \033[32m✓\033[0m %s\n' "$1"; pass=$((pass+1)); }
bad()  { printf '  \033[31m✗\033[0m %s\n' "$1"; fail=$((fail+1)); }
note() { printf '    %s\n' "$1"; }
head_() { printf '\n\033[1m%s\033[0m\n' "$1"; }

head_ "Prerequisites"
for b in llama-server llama-embedding; do
  if command -v "$b" > /dev/null 2>&1; then ok "$b on PATH"
  else bad "$b missing — brew install llama.cpp"; fi
done
if "$PYTHON" -c 'import numpy, pypdf' 2>/dev/null; then ok "python deps (numpy, pypdf)"
else bad "python deps missing — pip install -r requirements.txt"; fi

head_ "Submission files"
for f in metadata.json download_model.sh REPORT.md README.md; do
  [[ -f "$f" ]] && ok "$f present" || bad "$f missing"
done

if "$PYTHON" - <<'EOF' 2>/dev/null
import json, sys
m = json.load(open("metadata.json"))
required = ["team_id","domain","language_scope","african_alpha_claim","budget_laptop_claim",
            "submitter","cross_disciplinary_pairing","test_prompts","model"]
missing = [k for k in required if k not in m]
assert not missing, missing
assert m["domain"] == "corporate_enterprise"
assert len(m["test_prompts"]) == 2, "must be exactly 2 test prompts"
assert m["model"]["runtime"] == "llama.cpp"
assert m["budget_laptop_claim"] is True
sys.exit(0)
EOF
then ok "metadata.json valid (2 prompts, domain, runtime)"
else bad "metadata.json invalid or incomplete"; fi

# The evaluator reads _runtime.model_path; a mismatch with download_model.sh is
# the single most common way a submission fails before it is even scored.
MODEL_PATH="$("$PYTHON" -c 'import json;print(json.load(open("metadata.json"))["_runtime"]["model_path"])' 2>/dev/null)"
if grep -q "$(basename "$MODEL_PATH")" download_model.sh 2>/dev/null; then
  ok "download_model.sh filename matches _runtime.model_path"
else
  bad "download_model.sh does not mention $(basename "$MODEL_PATH")"
fi

if grep -qE '(CONFIRM|your-team-id|your-github|your-name|placeholder|TODO)' metadata.json; then
  bad "metadata.json still contains a placeholder"
  note "$(grep -nE '(CONFIRM|your-team-id|your-github|your-name|placeholder|TODO)' metadata.json | head -3)"
else
  ok "no placeholders left in metadata.json"
fi

head_ "Git hygiene"
if [[ -d .git ]]; then
  if git ls-files --error-unmatch '*.gguf' > /dev/null 2>&1; then
    bad "a .gguf file is tracked by git — this disqualifies the submission"
  else
    ok "no model weights tracked by git"
  fi
  if git check-ignore -q model/x.gguf 2>/dev/null; then ok "model/*.gguf is gitignored"
  else bad "model/*.gguf is not gitignored"; fi
else
  note "not a git repository — skipping"
fi

head_ "Model weights"
if [[ -f "$MODEL_PATH" ]]; then
  ok "$MODEL_PATH present ($(du -h "$MODEL_PATH" | cut -f1))"
else
  bad "$MODEL_PATH missing — run: bash download_model.sh"
  FAST=1
fi
if [[ -f model/bge-small-en-v1.5-q8_0.gguf ]]; then
  ok "embedding model present"
else
  bad "embedding model missing — run: bash download_embedding_model.sh"
  FAST=1
fi

if [[ "$FAST" == "1" ]]; then
  head_ "Result"
  printf '  %d passed, %d failed (behavioural checks skipped)\n\n' "$pass" "$fail"
  [[ "$fail" == "0" ]] && exit 0 || exit 1
fi

head_ "Ingestion"
if "$PYTHON" -m app ingest sample_docs > /tmp/doculo_ingest.log 2>&1; then
  ok "ingest sample_docs — $(grep -oE '[0-9]+ document\(s\), [0-9]+ chunk\(s\)' /tmp/doculo_ingest.log | tail -1)"
else
  bad "ingest failed"; note "see /tmp/doculo_ingest.log"
fi
# Second run must be a no-op: incremental re-ingest is a headline behaviour.
if "$PYTHON" -m app ingest sample_docs 2>&1 | grep -q "nothing changed"; then
  ok "re-ingest is a no-op when nothing changed"
else
  bad "re-ingest re-embedded unchanged documents"
fi

head_ "Grounded question answering (loads the model, ~1 min)"
if "$PYTHON" scripts/qa_eval.py --quiet > /tmp/doculo_qa.log 2>&1; then
  ok "QA regression set: $(tail -1 /tmp/doculo_qa.log | sed 's/.*: //')"
else
  bad "QA regression set did not pass in full"
  note "$(tail -1 /tmp/doculo_qa.log)"
  note "failures: $(grep -c '^\[FAIL\]' /tmp/doculo_qa.log 2>/dev/null || echo '?') — see /tmp/doculo_qa.log"
fi

head_ "Result"
printf '  %d passed, %d failed\n\n' "$pass" "$fail"
[[ "$fail" == "0" ]] && exit 0 || exit 1
