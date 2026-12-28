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

Follow the installation in the [README](README.md): clone the repository,
create the environment with `conda env create -f nfkn.yml` and install the
package with `pip install -e .`.

## Running the tests

Run the tests from the repository root:

    python -m pytest tests

Tests run automatically on GitHub for Linux, Windows and macOS with
Python 3.12 to 3.14.

## Submitting changes

- Add tests for new functionality in `tests/`.
- Use NumPy-style docstrings consistent with the existing code.
- Open pull requests against the `dev` branch.
