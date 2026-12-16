# Code style

Applies to `gravity/`, `scripts/`, `tests/` and `data/*.py`.

- **English only** in comments and docstrings. Strings the program matches, Spanish training data and user-facing messages stay as they are.
- **No comments inside a block of variable declarations.** Put a needed explanation on one line above the block or in the docstring; drop it if the code already says it.
- **One blank line between blocks of a different kind**: a group of assignments, an `if`/`for`/`while`/`with`/`try` block, and plain logic. No blank lines inside a group of consecutive assignments; usual PEP 8 spacing around `def` and `class`.
- **Lines at most 100 characters.** A condition that does not fit goes inside parentheses, one operand per line, with `and`/`or` leading. Same for long calls and expressions. No one-line `if x: return y` when it makes the line long.

Check: `awk 'length>100' gravity/*.py scripts/*.py tests/*.py data/*.py` prints nothing.
