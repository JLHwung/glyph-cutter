# Contributing

One change per pull request. Run the unit tests and the linter before opening it:

```sh
uv sync --extra cpu --group dev
uv run pytest
uv run ruff check
```

[`rust/`](rust/README.md) is a port of `src/glyph_cutter` that is held to the same output. A change to what
the Python package cuts or writes needs the same change there: record the new results, then make the port
match them.

```sh
uv run python rust/tools/golden.py
cd rust && cargo fmt && cargo clippy --all-targets && cargo test
```

The models are not in the repository. A change that needs a page to test with should name the
source and its licence in the pull request, and not commit the page.
