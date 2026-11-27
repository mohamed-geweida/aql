"""Aql compiler package."""
import sys

# The tree walks (AST conversion, semantic checks, TAC) recurse once per nesting level, so a
# long expression like `a + a + ... + a` (hundreds of terms) needs more than Python's default
# 1000 levels.
# shortcut: a fixed higher limit; rewrite the walks with explicit stacks if programs ever nest deeper.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
