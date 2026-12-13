"""Version strings that must agree before a release.

The release workflow checks the tag against `__version__`; these tests make the
other copies of the version fail in CI first, so a release cannot ship a
citation or changelog that names a different version.
"""

import re
from pathlib import Path

import flexible_ordinal

ROOT = Path(__file__).resolve().parents[1]
VERSION = flexible_ordinal.__version__


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_citation_file_names_the_package_version():
    assert re.search(rf"^version: {re.escape(VERSION)}$", _read("CITATION.cff"), re.MULTILINE)


def test_readme_citation_names_the_package_version():
    assert f"version = {{{VERSION}}}" in _read("README.md")


def test_changelog_has_a_section_for_the_package_version():
    assert re.search(rf"^## \[{re.escape(VERSION)}\]", _read("CHANGELOG.md"), re.MULTILINE)
