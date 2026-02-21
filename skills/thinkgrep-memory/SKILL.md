---
name: thinkgrep-memory
description: Operate a three-tier local memory system with thinkgrep (`tg`) using working memory plus short-term and long-term vector stores. Use when storing/retrieving conversational context, chunk-indexing files, bulk inserting notes, and maintaining daily memory workflows with backlinks.
---

# Thinkgrep Memory

## Overview

Use this skill to run memory workflows backed by the `tg` CLI and local files in `~/.memory`.

Install `tg` from GitHub with Cargo, then run `scripts/bootstrap.sh` once per machine to fetch model files.

Read `references/commands.md` for command examples.

## Quick Start

1. Install `tg`:
   `cargo install --git https://github.com/jasonjmcghee/thinkgrep.git --bin tg`
2. Run `scripts/bootstrap.sh`.
3. Run `scripts/mem-init` (from the thinkgrep repo) to initialize `~/.memory` tiers.
4. Store:
   `mem store "summary" --file ./note.md`
5. Recall:
   `mem recall "query"`

## Core Workflow

1. Keep `~/.memory/working.md` short.
2. Use `mem store` for durable insights (dual-write).
3. Use `mem recall` first, then direct `tg search --db ...` if needed.
4. Use `tg insert --chunk 1000 --overlap 150` for long files.
5. Use `tg bulk-insert <dir>` for many files.

## Extension Pattern: Daily Log

Build daily summaries without changing core storage.

1. Create `~/.memory/daily/YYYY-MM-DD.md`.
2. Build it from `~/.memory/long-term.vg/index.tsv` rows for that day.
3. Store backlinks as `db:id` plus optional `source_path:start-end`.
4. Use `rg '^000842\t' ~/.memory/long-term.vg/index.tsv` to find metadata quickly.
5. Use `tg get <id> --db ~/.memory/long-term.vg` to load payload.
6. Optionally insert day summaries into `~/.memory/daily.vg`.

## Guardrails

- Treat `working.md` as RAM, not archive.
- Keep short-term bounded by LRU.
- Keep long-term append-only.
- Include explicit summaries for better retrieval quality.
