# thinkgrep

### Install thinkgrep-memory agent skill

```bash
bash -c "$(curl -fsSL https://raw.githubusercontent.com/jasonjmcghee/thinkgrep/main/scripts/install-skill.sh)"
```

### Install thinkgrep (only)

```bash
cargo install --git https://github.com/jasonjmcghee/thinkgrep.git
```

Usage:

```shell
thinkgrep (tg) - semantic memory search

usage: tg <command> [args] [--db <path.vg>] [--also <path.vg>]

commands:
  init [--max <n>] [--top <k>]    create new .vg database
  insert <summary> [--content <text> | --file <path> | -] [--chunk <chars>] [--overlap <chars>]
  bulk-insert <file|dir>... [--chunk <chars>] [--overlap <chars>]
  search <query> [--top <k>]
  get <id>
  forget <id>                     remove from active set (tombstone)
  count
  list                            show items in LRU order
  prune                           evict to max_items
  path                            print db path
```
