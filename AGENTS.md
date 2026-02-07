# Repository Guidelines

## Project Structure
- `cs336_basics/` contains the core implementation (e.g., `bpe.py`, `tokenizer.py`).
- `tests/` holds the pytest suite, with helpers in `tests/adapters.py` and snapshots in `tests/_snapshots/`.
- `data/` is for downloaded datasets; it is gitignored and should stay local.
- `cs336_spring2025_assignment1_basics.pdf` is the assignment handout.
- `make_submission.sh` is the submission helper script.

## Build, Test, and Development Commands
- `uv run <python_file_path>` runs a module or script in the managed environment.
- `uv run pytest` runs the full test suite.
- `uv run pytest tests/test_tokenizer.py -k <name>` runs a targeted subset of tests.
- Dataset download commands live in `README.md` and should be run inside `data/`.

## Coding Style & Naming Conventions
- Python 3.11+ with 4-space indentation and PEP 8 conventions.
- Ruff is configured with `line-length = 120`; keep lines at or below 120 chars.
- Use `snake_case` for functions/variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants.
- Test files follow the `test_*.py` naming pattern.

## Testing Guidelines
- Framework: pytest.
- Implementations are wired through `tests/adapters.py`; keep adapters minimal and deterministic.
- Snapshot data is stored in `tests/_snapshots/`; update only when expected behavior changes.

## Commit & Pull Request Guidelines
- Recent commits use short, plain-English summaries without prefixes (e.g., “Fix typing for run_load_checkpoint”).
- PRs should include a brief summary, the tests run (or reason not run), and links to relevant issues/handout sections.
- Do not commit large datasets; keep them in `data/`.
