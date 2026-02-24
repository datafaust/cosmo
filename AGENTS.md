cd /path/to/your/repo
cat > AGENTS.md <<'EOF'
# AGENTS.md — Repo instructions for Codex

## Goals
- Prefer small, reviewable PRs (one concern per PR).
- Don’t change architecture unless the task explicitly calls for it.

## Dev workflow (always follow)
- Before coding: identify where the change belongs and outline a plan.
- After coding: run formatting/lint + tests for affected parts.
- If tests are slow/unavailable, at least run the smallest available smoke check and explain what you ran.

## Safety / secrets
- Never print or exfiltrate secrets. Do not add real keys/tokens to the repo.
- If configuration is needed, update example/template files and document the required env vars.

## Style / hygiene
- Match existing conventions in the touched area.
- Keep changes minimal; avoid drive-by refactors.
- Update docs/comments only when behavior changes.

## Git expectations
- Use a descriptive branch name.
- Commit messages: concise and scoped.
EOF