"""Regression tests pinning the shipped package version (per-release).

The shipped v0.6.0 release forgot the version bump: ``src/agentfuse/__init__.py``
and ``pyproject.toml`` both carried ``0.5.0`` while the latest tag was ``v0.6.0``,
so ``agentfuse --version`` reported ``0.5.0`` on a v0.6.0 install and ``pip
install`` of v0.6.0 installed a wheel named ``agentfuse-0.5.0`` (git history proves
every prior release bumped ``__version__``; the v0.6.0 tag did not). v0.7.0 bumped
both to ``0.7.0`` and added this guard; it is updated per release so the version
stays honest and the two sources can never drift apart again.

v0.10.0 extended the lockstep to the human-facing surfaces the v0.9.0 tag let
drift: both README locales still announced v0.8.0 as the newest release and only
a separate site commit kept ``web/site.json`` in step. Those two surfaces now have
durable guards here (they derive the expected release from ``pyproject.toml`` so
they keep working across future bumps).

* ``test_version_is_0_11_0`` is the red->green pin: it FAILS on a stale source
  and is updated per release.
* ``test_version_matches_pyproject`` is the durable anti-drift guard: the package
  version must always equal the version declared in ``pyproject.toml``.
* ``test_cli_version_reports_0_11_0`` pins the user-facing ``agentfuse --version``.
* ``test_readmes_announce_shipped_release`` pins the release note in both locales.
* ``test_site_content_version_matches_version`` pins ``web/site.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import agentfuse
from agentfuse.cli import main

from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"

# The shipped release this source is tagged as. Bump together with
# src/agentfuse/__init__.py and pyproject.toml on every release (the v0.6.0
# release forgot this bump — this pin makes a forgotten bump fail CI).
SHIPPED_VERSION = "0.11.0"

VERSION_RE = re.compile(r"v(\d+\.\d+\.\d+)")


def _pyproject_version() -> str:
    text = PYPROJECT.read_text(encoding="utf-8")
    match = re.search(r"^version\s*=\s*\"([^\"]+)\"", text, re.MULTILINE)
    assert match, "pyproject.toml has no [project] version field"
    return match.group(1)


def _version_key(v: str) -> tuple[int, int, int]:
    return tuple(int(part) for part in v.split("."))  # type: ignore[return-value]


def test_version_is_0_11_0():
    """Pin ``agentfuse.__version__`` to the shipped release (red on a stale source)."""
    assert agentfuse.__version__ == SHIPPED_VERSION, (
        f"agentfuse.__version__ is {agentfuse.__version__!r}, expected "
        f"{SHIPPED_VERSION!r} — the package version must match the shipped "
        f"release tag (v0.6.0 shipped with a stale 0.5.0 string; this pin "
        f"makes a forgotten bump fail CI)."
    )


def test_version_matches_pyproject():
    """The package version must equal the version declared in pyproject.toml.

    The v0.6.0 drift happened because there was no guard tying
    ``__version__`` to ``pyproject.toml``'s ``[project] version``; both were
    stale at 0.5.0. This keeps the two version sources in lock-step so a future
    release that bumps one but not the other fails CI.
    """
    pyproject_version = _pyproject_version()
    assert agentfuse.__version__ == pyproject_version, (
        f"agentfuse.__version__ ({agentfuse.__version__!r}) does not match "
        f"pyproject.toml version ({pyproject_version!r}) — the two version "
        f"sources drifted apart (the v0.6.0 root cause)."
    )


def test_cli_version_reports_0_11_0():
    """``agentfuse --version`` must report the shipped release (cli.py wires it
    to ``__version__`` via ``click.version_option``)."""
    result = CliRunner().invoke(main, ["--version"])
    assert result.exit_code == 0
    assert SHIPPED_VERSION in result.output, (
        f"`agentfuse --version` did not report {SHIPPED_VERSION!r}; got: "
        f"{result.output!r}"
    )


def test_readmes_announce_shipped_release():
    """Both README locales must announce the shipped release, not an older one.

    The v0.9.0 tag shipped with a ``v0.8.0`` release note in README.md and
    README.en.md (no test covered either file). The expected version is derived
    from ``pyproject.toml`` so this guard survives future bumps unchanged.
    """
    version = _pyproject_version()
    for name in ("README.md", "README.en.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert f"v{version}" in text, (
            f"{name} must announce the current release v{version} (the v0.9.0 "
            f"tag shipped with a stale v0.8.0 release note in both locales)."
        )
        mentioned = VERSION_RE.findall(text)
        assert mentioned, f"{name} mentions no release version at all"
        newest = max(mentioned, key=_version_key)
        assert newest == version, (
            f"{name} mentions v{newest} as its newest release, but the package "
            f"is v{version} — the release note is stale."
        )


def test_site_content_version_matches_version():
    """``web/site.json`` content_version must track the package version.

    This repo uses the v-prefixed style (``"v0.11.0"``); the site source is the
    only file that needs the bump (generated HTML/JS copies are derived).
    """
    data = json.loads((ROOT / "web" / "site.json").read_text(encoding="utf-8"))
    assert data["content_version"] == f"v{_pyproject_version()}", (
        "web/site.json content_version must track the package version "
        "(v-prefix style is the convention in this repo)."
    )
