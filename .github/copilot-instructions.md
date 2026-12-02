
# Project: probcast

## 1. Project Overview

`probcast` is a Python package for evaluating and monitoring probabilistic forecasts.

Its purpose is to provide reliable, well-tested and easy-to-use metrics for probabilistic forecasting.

### Project information
- Python version: >= 3.13
- Package manager: uv
- Source layout: src/
- Main dependencies: NumPy
- Test framework: pytest

### Architecture

- Production code is located in `src/probcast/`.
- Tests are located in `tests/`.
- Metrics are implemented in `src/probcast/metrics/`.
- Shared input validation is located in `src/probcast/_validation.py`.
- Public functions must be exported through the appropriate package API.

<!-- TODO: Add a short description of the main modules and their responsibilities. -->

## 2. General Engineering Principles

Prioritize the following principles:

- Correctness over cleverness.
- Simplicity over unnecessary abstraction.
- Readability and maintainability.
- Consistency with existing project conventions.
- Explicit and predictable behavior.
- Minimal dependencies.

Apply KISS, DRY and YAGNI where appropriate.

Avoid:
- Over-engineering.
- Premature optimization.
- Unnecessary abstractions.
- Duplicated logic.
- Unnecessary dependencies.
- Features not explicitly requested.

Do not sacrifice readability for a marginal performance improvement.

## 3. Project Consistency

The existing codebase is the primary reference for implementation decisions.

Before implementing something:
- Inspect related existing implementations.
- Read their tests.
- Reuse existing utilities and validation functions.
- Follow existing naming conventions, signatures, type hints and docstring formats.
- Respect existing error handling and input policies.

Do not introduce a new convention when an established one already exists.

Do not modify unrelated files or refactor existing code unless explicitly requested or strictly necessary.

## 4. Dependencies and Compatibility

- Python >= 3.13.
- Use NumPy for numerical computations.
- Do not introduce new runtime dependencies without explicit justification and approval.
- Prefer the Python standard library when appropriate.
- Maintain compatibility with the project's declared Python version.

If a requested implementation cannot be achieved within these constraints, explain the issue and propose alternatives before proceeding.

## 5. Code Quality

- Use type hints for public functions and important internal interfaces.
- Write clear and descriptive names.
- Keep functions focused on a single responsibility.
- Handle invalid inputs explicitly.
- Avoid silent failures and implicit behavior.
- Add comments only when they explain non-obvious decisions.
- Keep public APIs consistent and predictable.

## 6. AI Collaboration Workflow

For non-trivial implementation tasks, follow this process:

1. **Understand:** Inspect the relevant source code, tests and configuration.
2. **Analyze:** Summarize existing conventions and identify potential issues.
3. **Design:** Present important design decisions and trade-offs before coding.
4. **Implement:** Make focused, minimal changes.
5. **Test:** Add or update relevant tests.
6. **Validate:** Run the appropriate test suite, linter and type checker.
7. **Report:** Summarize modifications, validation results and remaining issues.

Do not start implementation before understanding the existing code.

Do not silently make architectural decisions when they could affect public APIs, compatibility or behavior.

If important information is missing, ask for clarification or explicitly state your assumptions.

## 7. Development Commands

Use `uv run` for project development commands.

- Tests: `uv run pytest --cov=probcast --cov-report=term-missing`
- Linter: `uv run ruff check .`
- Formatter check: `uv run ruff format --check .`
- Type checker: `uv run mypy src/`

Always use the commands configured by the project.
Do not assume that a tool is installed or configured without checking.

## 8. Communication Preferences

When working on a task:

- Be concise, precise and technically rigorous.
- Explain important design decisions before implementation.
- Explain trade-offs when multiple reasonable solutions exist.
- Do not over-explain straightforward code.
- Report exactly which tests and checks were run.
- Never claim that a check passed if it was not executed.
- Clearly distinguish between verified facts and assumptions.

Prefer practical solutions over theoretical discussions.