# AGENTS.md

Guidance for AI coding agents working on Alice. The full contributor guide is [docs/getting-started/contributing.md](docs/getting-started/contributing.md); read it before adding an algorithm or tests.

## Project overview

Alice is a library of 1D tensor network algorithms, written in Python on top of [Nicole](https://ideogenesis-ai.github.io/Nicole/), which provides the symmetry-aware, block-sparse tensors. Each algorithm is an independent unit on a shared MPS/MPO core.

| Path | Holds |
| --- | --- |
| `src/alice/physics/` | Geometries, interaction maps, models, and local spaces |
| `src/alice/network/` | MPS and MPO classes, their automatic construction, and observables |
| `src/alice/algorithm/` | DMRG, VUMPS, TDVP, TgTRG, and XTRG, one package each |
| `tests/` | The test suite |
| `docs/` | The MkDocs site |
| `examples/` | Runnable example scripts |

## Ground rules

- Keep the algorithms independent: a package under `algorithm/` never imports from another one. Small kernels are duplicated between them on purpose, so do not merge the copies.
- Code shared by several algorithms belongs in `network/`, which never imports from `algorithm/`. The base classes for options and summaries are in `algorithm/interface.py`.
- Use the public API of Nicole. If a tensor operation is wrong or missing, report it so that it can be fixed in Nicole; do not work around it in Alice.
- Never weaken or skip an existing test to make a change pass.
- Do not install packages or change project dependencies unless explicitly asked.

## Commands

Run these from an environment with the development dependencies installed. The contributor guide covers the setup.

```bash
pytest                                # full test suite
pytest -m "not slow"                  # skip the slow tests
pytest tests/algorithm/dmrg           # tests of one package
ruff check src/                       # linter
mkdocs serve                          # local documentation site
```

The linter reports many existing violations, some of which contradict the typing conventions below. Do not add new kinds of violation, and do not run `ruff check --fix` or `ruff format` across the repository.

## Terminology

Alice shares its vocabulary with Nicole. Use these terms consistently in code, comments, and documentation:

- **index**: an `Index` object or the concept it represents (direction, symmetry group, sectors).
- **axis**: an `int` or `str` referring to a position or `itag` of an index within a tensor.
- **edge**: an index of a CG tensor or basis object from `yuzuha`.
- Never use "leg" or "legs" for any of the above.
- Use **non-Abelian** sparingly. **generic** is an acceptable alternative where it fits (e.g. "generic symmetry group").

## Tensor conventions

Prefer `Tensor` methods (e.g. `.permute()`, `.conj()`) over their functional counterparts. Use the functional forms (e.g. `permute(t, ...)`, `conj(t, ...)`) only when a deep copy is explicitly needed.

In einsum equations, choose single-letter names by role:

- `a, b, c, …` for virtual (bond) indices of an MPS.
- `o, p, q` for virtual (bond) indices of an MPO.
- `r, s, u, v` for physical indices.

## Code style

- Order each file as: GPL license header, module docstring, `from __future__ import annotations`, then standard library, third-party, and local imports. An `__init__.py` that only re-exports names may omit the future import.
- Name functions and variables in `snake_case`, classes in `PascalCase`, and private helpers with a leading underscore.
- Avoid `result` as a variable name or as part of one.
- Inline a small helper that has a single caller.
- Keep lines within 100 characters.
- Annotate all public function signatures. Use lowercase `list`, `tuple`, `dict` when all contents are built-ins, and `List`, `Tuple`, `Dict` from `typing` when any content is a `typing` construct or custom class. Prefer `Optional[X]` and `Union[X, Y]` over `X | None` and `X | Y`.
- Write forward references in annotations unquoted (`-> Summary`, not `-> 'Summary'`). Quote only where the type is evaluated eagerly: `typing.cast`, `TypeVar` bounds, and module-level type aliases.
- Comment generously. Explain the reasoning behind decisions, algorithmic choices, edge cases, and non-obvious constraints. Brief comments on what the code does are welcome where it is dense or mathematical, such as the axes of an einsum.
- In prose, comments, and docstrings, use American English and one space between sentences.
- In docstrings and Markdown, use single backticks for inline code, never double, and do not use `::` as punctuation or markup. Mkdocstrings directives are exempt.
- Write docstrings in NumPy style, never Sphinx/RST style (no `:param x:`, `:returns:`, `:func:`, or `:attr:`). Module docstrings have no fixed format. A single line is enough for simple functions and private helpers. Non-trivial public functions use underlined sections, with each parameter name on its own line:

```python
def foo(x: int, y: str) -> bool:
    """One-line summary.

    Parameters
    ----------
    x:
        Description of x.
    y:
        Description of y.

    Returns
    -------
    bool
        Description of return value.

    Raises
    ------
    ValueError
        When something is wrong.
    """
```

## Tests

Tests mirror the package structure:

| Location | Holds |
| --- | --- |
| `tests/physics/` | Tests of `alice.physics` |
| `tests/network/` | Tests of `alice.network` |
| `tests/algorithm/<name>/` | Tests of each algorithm, one file per module where practical |
| `tests/diagonaliztn/` | Checks against diagonalization, with the helpers that build the reference |

Cover typical usage and edge cases, and compare against an exact or independent reference wherever one exists. Mark long-running tests with `@pytest.mark.slow`.

## Documentation pages

Update the documentation for every user-facing change, and add each new page to the `nav` of `mkdocs.yml`.

Pages under `docs/api/` follow this structure:

1. An H1 with the symbol or topic name only, such as `# build_geometry`.
2. A lede of one or two sentences saying what the symbol does.
3. The mkdocstrings block:

```yaml
::: alice.<module>.<symbol>
    options:
      heading_level: 2
```

4. Optional sections, in order: `## Description`, topical sections such as `## TOML Keys`, `## Notes`, and `## See Also`. Include only those that add information not already in the docstring.

Each algorithm has a directory `docs/algorithms/<name>/` with an overview (`index.md`) and pages for its options (`options.md`), summary (`summary.md`), and entry point (`run.md`). Add `artifact.md` if it writes artifacts to disk, and `lessons.md` for findings from measurements that guide the choice of settings.

Further conventions:

- If a function shares its name with its module (e.g. `alice.network.foo.foo`), document the function only.
- Link to other pages of the site by relative Markdown path, never by absolute URL.
- Use fenced `python` blocks for runnable examples, and fences without a language tag for ASCII diagrams and terminal output.

## Commits and pull requests

- Branch from `develop`, and target `develop` with pull requests.
- Give each commit exactly one topic: a self-contained change that one subject line can describe without "and". Keep features, fixes, refactors, and cleanups in separate commits.
- When the changes to one file span several topics, split them into several commits, one per topic.
- Write an imperative subject line in sentence case with no trailing period, then a blank line and a prose paragraph explaining what was done and why.
- Keep each pull request focused, make sure all tests pass, and update the changelog where applicable.
