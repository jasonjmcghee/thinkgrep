# thinkgrep memory commands

## Setup

```bash
cargo install --git https://github.com/jasonjmcghee/thinkgrep.git
scripts/bootstrap.sh
```

## Initialize memory tiers

```bash
mem-init
```

## mem wrapper

```bash
mem store "summary" --content "text"
mem store "summary" --file ./note.md
mem recall "query"
mem forget 000042
```

## Insert and search

```bash
tg insert "summary" --content "text" --db ~/.memory/short-term.vg --also ~/.memory/long-term.vg
tg insert "summary" --file ./long-note.md --db ~/.memory/short-term.vg --also ~/.memory/long-term.vg --chunk 1000 --overlap 150
tg bulk-insert ./notes --db ~/.memory/short-term.vg --also ~/.memory/long-term.vg --chunk 1000 --overlap 150
tg search "query" --db ~/.memory/short-term.vg --top 20
tg get 000042 --db ~/.memory/short-term.vg
```

## Backlinks and FTS

```bash
rg "your phrase" ~/.memory/long-term.vg/docs ~/.memory/long-term.vg/chunks
rg '^000842\t' ~/.memory/long-term.vg/index.tsv
```
