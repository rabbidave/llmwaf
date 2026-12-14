# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""clef2_head.py - run NetProjects' clef2_mlx /v1/systemone server (GGUF path) on Windows, unmodified.

  python clef2_head.py --model-dir <localized Clef-2-GGUF dir> serve --gguf F.gguf --head-dir D --llama-url URL ...

clef2_mlx.head_np (the NumPy head) imports one helper, _nest, from clef2_mlx.head, which imports mlx at module
level; mlx does not exist on Windows. This registers a stand-in clef2_mlx.head carrying only _nest (the same
six lines) before importing the server, so the downloaded package runs as published. Everything after the
"--model-dir DIR" pair is passed to clef2_mlx.server.main.
"""
import sys
import types


def _nest(flat):
    tree = {}
    for key, value in flat.items():
        node = tree
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return tree


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] != "--model-dir":
        raise SystemExit("usage: clef2_head.py --model-dir DIR serve ...")
    sys.path.insert(0, argv[1])
    import clef2_mlx  # noqa: F401 - the package, from the localized model dir
    stub = types.ModuleType("clef2_mlx.head")
    stub._nest = _nest
    sys.modules["clef2_mlx.head"] = stub
    from clef2_mlx import server
    return server.main(argv[2:])


if __name__ == "__main__":
    main()
