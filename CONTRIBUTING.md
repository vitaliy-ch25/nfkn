# Contributing to nfkn

Thank you for your interest in nfkn. Bug reports, questions, suggestions and
code contributions are welcome. nfkn is a hobby project, so answers may take
some time.

## Reporting bugs and requesting features

Please open an [issue](https://github.com/vitaliy-ch25/nfkn/issues). For bugs,
include the nfkn, PyTorch and Python versions, your operating system, a minimal
code example and the full error message. For larger changes, please open an
issue to discuss them before starting work.

## Development setup

Follow the developer installation in the [README](README.md): clone the
repository and create the environment with
`conda env create -f nfkn-dev.yml`.

## Running the tests

Run the tests from the repository root:

    python -m pytest tests

Tests run automatically on GitHub for Linux, Windows and macOS with
Python 3.12 to 3.14.

## Building the documentation

The pages in `docs/` are built with Sphinx. Most of their text is included from
`README.md`, and the API reference comes from the docstrings:

    python -m pip install -e ".[docs]"
    python -m sphinx -W docs docs/_build

Then open `docs/_build/index.html` in a browser.

## Submitting changes

- Add tests for new functionality in `tests/`.
- Use NumPy-style docstrings consistent with the existing code.
- Open pull requests against the `dev` branch.
