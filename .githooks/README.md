# Git hooks for stoxsim

This directory contains `pre-commit` — a guard that rejects commits
containing files larger than 1 MB or paths under editor-cache directories
(`.puku/`, `.puku.bak/`, `.agents/`, `.claude/`, etc.).

## Why

Without this hook, the Puku AI editor regenerates a 175 MB SQLite database
(`.puku/puku-embeddings.db`) inside the project tree on every save. A casual
`git add . && git commit -m "..."` will stage that file and any push will
fail with GitHub's 100 MB file-size limit (GH001).

The hook makes that mistake a **hard, immediate failure** at `git commit`
time, so you never get a 77 MiB surprise at `git push`.

## Setup (one-time per clone)

The hooks path is local repo config, not committed, so each clone must
opt in:

```bash
git config core.hooksPath .githooks
```

(Windows / PowerShell: `git config core.hooksPath .githooks` works the same.)

You can verify with:

```bash
git config --get core.hooksPath   # → .githooks
```

## What it blocks

- Files > 1 MB anywhere in the staged diff.
- Anything inside `.puku/`, `.puku.bak/`, `.agents/`, `.claude/`,
  `.venv/`, `runs/`, `.pytest_cache/`, `__pycache__/`, `*.egg-info/`,
  `*.parquet/`, `*.csv/`, `*.pyc/`.

## Bypass (don't, unless you really need to)

```bash
git commit --no-verify
```

## Test it

```bash
git add .puku/puku-embeddings.db
git commit -m "should be blocked"
# expected: "FORBIDDEN: .puku/puku-embeddings.db is inside .puku"
#           "pre-commit hook blocked this commit."
#           exit code 1
```