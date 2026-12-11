#!/usr/bin/env bash
# Small helpers sourced by linux/start.sh. No side effects on load.

# Total / available system RAM in GiB, independent of the user's locale.
# `free` translates its row labels ("Mem:" -> "Mem.:", "Memória:"), so the
# label is never matched; the second line is always the memory row.
_free_gib() {   # $1 = column number in `free -g` (2 total, 7 available)
    LC_ALL=C free -g | awk -v c="$1" 'NR==2 {print $c; exit}'
}
