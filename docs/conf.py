"""Configuration of the Sphinx documentation."""

import re
from importlib.metadata import version as installed_version
from pathlib import Path

project = "nfkn"
author = "Vitaliy Kolodyazhniy"
copyright = f"2026-2027, {author}"  # noqa: A001
version = release = installed_version("nfkn")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = f"nfkn {release}"

myst_heading_anchors = 3
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # the docstrings describe the types
napoleon_google_docstring = False


def insert_readme_sections(app, docname, source):
    """Replace a line like [[Examples]] by this section of README.md, one heading level up."""
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"</?details.*?>\n|<summary>.*?</summary>\n", "", readme)
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", readme, re.M | re.S))

    def insert(match):
        text = re.sub(r"^#(?=## )", "", sections[match[1]], flags=re.M)
        return text.strip()

    source[0] = re.sub(r"^\[\[(.+?)\]\]$", insert, source[0], flags=re.M)


def setup(app):
    app.connect("source-read", insert_readme_sections)
