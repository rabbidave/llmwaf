"""One version everywhere: pyproject.toml, __init__, the CLI's --version and the OCSF product block."""

import os
import re
import tomllib
import unittest

SA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _grab(name: str, pattern: str) -> str:
    with open(os.path.join(SA, name), encoding="utf-8") as f:
        m = re.search(pattern, f.read(), re.M)
    assert m, f"{name}: no version found"
    return m.group(1)


class VersionTest(unittest.TestCase):
    def test_versions_agree(self):
        with open(os.path.join(SA, "pyproject.toml"), "rb") as f:
            want = tomllib.load(f)["project"]["version"]
        found = {
            "__init__.py": _grab("__init__.py", r'^__version__ = "([^"]+)"'),
            "__main__.py": _grab("__main__.py", r'^__version__ = "([^"]+)"'),
            "ocsf_emit.py": _grab("ocsf_emit.py", r'"version": "([^"]+)"'),
        }
        self.assertEqual({k: want for k in found}, found, f"pyproject.toml says {want}")


if __name__ == "__main__":
    unittest.main()
