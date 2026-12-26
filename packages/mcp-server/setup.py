"""Build hook that bundles the docs this server serves as MCP resources.

The 8 `dunetrace://docs/*` resources read Markdown that lives at `<repo-root>/docs/`,
outside this package. setuptools can only ship files from *inside* the package
directory, so a plain build produced a wheel of three .py files and every doc
resource answered "(doc not found)" once installed — invisible during development,
because an editable install resolves back to the repo and works fine.

This copies them into `dunetrace_mcp/_docs/` at build time. The copy is generated,
never committed (see .gitignore), so `docs/` stays the single source of truth and
there is no second copy to drift.

Everything else is declared in pyproject.toml; this file exists only for the hook.
"""

from __future__ import annotations

import contextlib
import pathlib
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

# Keep in sync with the _read_doc(...) calls in dunetrace_mcp/server.py.
# test_docs_packaging.py asserts these two lists match, so adding a resource
# without adding it here fails the suite rather than shipping a broken build.
BUNDLED_DOCS = [
    "detectors.md",
    "integrate-autogen-agent.md",
    "integrate-crewai-agent.md",
    "integrate-custom-python-agent.md",
    "integrate-dify.md",
    "integrate-haystack-agent.md",
    "integrate-langchain-agent.md",
    "integrate-langdock.md",
    "integrate-litellm.md",
    "integrate-llamaindex.md",
    "integrate-google-adk.md",
    "integrate-openai-agents.md",
    "integrate-pydantic-ai.md",
    "integrate-smolagents.md",
    "integrate-typescript-agent.md",
    "integrate-vercel-ai.md",
    "integrations/voice-frameworks.md",
    "mcp-server.md",
    "policies.md",
]

_HERE = pathlib.Path(__file__).resolve().parent
_REPO_DOCS = _HERE.parents[1] / "docs"
_DEST = _HERE / "dunetrace_mcp" / "_docs"


@contextlib.contextmanager
def _docs_in_package():
    """Have the served docs inside the package tree for the length of a build.

    In a checkout they are copied in and removed again afterwards. A leftover copy
    would shadow the live docs in an editable install, and would hide a build that
    had stopped bundling them.

    In an unpacked sdist (it has a PKG-INFO, a checkout does not) they are already
    there, and there is no repo to copy from.
    """
    if (_HERE / "PKG-INFO").is_file():
        missing = [name for name in BUNDLED_DOCS if not (_DEST / name).is_file()]
        if missing:
            raise SystemExit(f"Cannot build: this sdist lacks bundled docs: {', '.join(missing)}.")
        yield
        return

    missing = [name for name in BUNDLED_DOCS if not (_REPO_DOCS / name).is_file()]
    if missing:
        raise SystemExit(
            f"Cannot build: BUNDLED_DOCS lists files that don't exist in "
            f"{_REPO_DOCS}: {', '.join(missing)}. Fix the list in setup.py."
        )

    shutil.rmtree(_DEST, ignore_errors=True)
    try:
        for name in BUNDLED_DOCS:
            # A name may carry a subdirectory (integrations/...). Mirror it rather
            # than flattening, so _read_doc can use one repo-relative path for both
            # the wheel and the checkout.
            dest = _DEST / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_REPO_DOCS / name, dest)
        yield
    finally:
        shutil.rmtree(_DEST, ignore_errors=True)


class BuildPyWithDocs(build_py):
    def run(self) -> None:
        # An editable install reads the repo's docs live; see _read_doc.
        if getattr(self, "editable_mode", False):
            super().run()
            return
        with _docs_in_package():
            super().run()


class SdistWithDocs(sdist):
    """`python -m build` builds the wheel FROM the sdist, so the docs have to be in
    it too. Hooking build_py alone shipped 0.4.8 and 0.4.9 without any docs."""

    def run(self) -> None:
        with _docs_in_package():
            super().run()


setup(cmdclass={"build_py": BuildPyWithDocs, "sdist": SdistWithDocs})
