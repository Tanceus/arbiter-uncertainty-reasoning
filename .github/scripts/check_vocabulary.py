"""Fail if a repository file or commit message contains a term from a fixed denylist.

The denylist is stored as SHA-256 digests of lower-case words so that this file does not
itself contain any of the terms. Matching is whole-word and case-insensitive with the same
notion of a word as ``grep -w``: a maximal run of letters, digits and underscores.
The repository URL slug is the only allowed context for one of the terms.

Usage:
    python .github/scripts/check_vocabulary.py            # every file git knows (not ignored)
    python .github/scripts/check_vocabulary.py --commits  # plus every commit message
Exit status 1 on any hit.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

DENY_SHA256: frozenset[str] = frozenset(
    {
        "0c95c7ece1ce1a9750275ef1c6d7ad6b278f70d66592207783ffe7d58474cc01",
        "1e2ea6d9b72e685b53e26f41837abfc797c38cb6a7ad7b750ed3cac269fcc062",
        "2552b1c0272ab701af519fff4e4299f03720e72a3e3b57f7214b81d13c7eceff",
        "29e2ebed8cc2f524c4d79f345a41b5119436c8df2195d2bb94f8250316827dda",
        "2cbeff0611f101e63c0942e3b1306cc988bc6f5cb0c5de932760f10e5966fa67",
        "2e6839f29b1ea4ae7bedab9223832ba40e51fd637755656065729aca231e2c86",
        "371f7e4223809d8bce3d52f6a5358e47c4b57aa00cbe0a4d8b47d74f010dffa6",
        "3bfc269594ef649228e9a74bab00f042efc91d5acc6fbee31a382e80d42388fe",
        "3de1580490d2abf875facdf5acf9d01a071b638e7ad52294628f31e392f0746c",
        "3e8286044388886ee0875bb280f40fc655f55c2016794d6eee8a6012f9555f29",
        "4d7594e57f7d03f35ede2d316cda4cdb7df66b28963738e836a2f16d9fc9eb4d",
        "544c9058c4466d0be1f5cea8b9eb74a1e75e6da39a264d7cd8b8605be36c433c",
        "5879092f86c5e019a15c84f6e0fbaec3d7d92c18976c93646ae0b010de1146f3",
        "5d166dd6378ca19b723acec7b996b1ff0f0eff3dd5c5f10709577eaf3b2363c8",
        "66cd9688a2ae068244ea01e70f0e230f5623b7fa4cdecb65070a09ec06452262",
        "7dfef7aed2105b7eceb4d34e1ad84fdad4693bd5de041e1b47079efeb6001a83",
        "8e38a1ea5c681c8e9a08f1af465f1f07d33d931de8f71af45ecbe957751c9a86",
        "8e7e3ff9c84fb08d79d6544ae6803a0a68df5677ca4ea055db6d4f8cca09c768",
        "9049697da52b7e0efb06ef942d752352a8336c4cc657b095b882a63495d75d51",
        "948fe603f61dc036b5c596dc09fe3ce3f3d30dc90f024c85f3c82db2ccab679d",
        "955f61d638d317be96b42c9b3095a687b534b375252bcd24c91f79859f220b4a",
        "98650c35cd5ea2afde8468b6d1866d3de00c715eb34044136bc3aad5c9b7b3db",
        "9b97ac5e767e5393cd0eed09a8e51b6f3775eba38f792593ea016e8ba9e996b0",
        "a8792157cb4f27fb949c035f45518c61e884bb86e6f420204379c2baa8beb66e",
        "b6c45863875e34487ca3c155ed145efe12a74581e27befec5aa661b8ee8ca6dd",
        "bbd439c55abbdc6875aa7d18d7f2e09c017f37895c9b9554ebf9ab7427f697f0",
        "c2f3e1cb321d8aefe3dc6d01190ef8225b3097bd9306a4c331cef223fb39cdb6",
        "d277670919a94ba361be1887d39852c3f31d7eed817343cbb70fcd8910841f86",
        "d294fcce0cc88587843099d85dd805aeef1b09a63b0db1dd3e4dc62a343c1db5",
        "e0d2747b9ab7abb6eb65e0373fa1b428a28bd6d8a2380106dcc080f58005ee14",
        "e29ccc00b2e54f1d65d04843248a339769f4cab7a452ae21eab581b4e2e08b60",
        "e4d693d24e646cb7878426225d90d2607fd40e2e7c82f4cf8246b2cc3e0decb8",
        "e5b1f8e95c2b2c765648c60b62a1842cb3cbb13e5223b077aa0bf55b47fb19b1",
        "e9da86d351cf9a7642d8c50195c3f466220911a15c177809bd1161a51e8c5f24",
        "edf1eb932299d2c1e3c973f57e454fbdf5aceeed86bae113708c69d9adc737f4",
        "ee8616502dd081f3f250cdef1b5f1c40a7be6b5eedd5936f26dccb2c5e312131",
        "fb04dcb6970e4c3d1873de51fd5a50d7bb46b3383113602665c350ec40b5f990",
    }
)

# LICENSE holds the verbatim Apache License 2.0 text, which must not be edited; section 6 of
# that text contains one denied term. It is the only exempt file.
EXEMPT_FILES = frozenset({"LICENSE"})

# The repository slug is allowed verbatim (it appears in the citation URL).
ALLOWED_SLUG = "-uncertainty-reasoning"
WORD = re.compile(r"\w+")


def _digest(word: str) -> str:
    return hashlib.sha256(word.lower().encode("utf-8")).hexdigest()


def hits(text: str) -> list[tuple[int, str]]:
    """(line number, word) for every denied word in ``text``."""
    found: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        cleaned = re.sub(r"\w+" + re.escape(ALLOWED_SLUG), " ", line)
        found.extend((lineno, w) for w in WORD.findall(cleaned) if _digest(w) in DENY_SHA256)
    return found


def repo_files(root: Path) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return [root / p for p in out.split("\0") if p]


def check_files(paths: Iterable[Path], root: Path) -> list[str]:
    problems: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue  # binary file
        rel = path.relative_to(root).as_posix()
        if rel in EXEMPT_FILES:
            continue
        for word in WORD.findall(rel):
            if _digest(word) in DENY_SHA256:
                problems.append(f"{rel}: denied term in path")
        text = data.decode("utf-8", errors="replace")
        problems.extend(f"{rel}:{n}: denied term" for n, _ in hits(text))
    return problems


def check_commits(root: Path) -> list[str]:
    log = subprocess.run(
        ["git", "log", "--all", "--format=%H%x00%B%x00"],
        cwd=root,
        capture_output=True,
        check=False,
    ).stdout.decode("utf-8", errors="replace")
    parts = log.split("\0")
    problems = []
    for sha, body in zip(parts[0::2], parts[1::2], strict=False):
        problems.extend(f"commit {sha.strip()[:12]}:{n}: denied term" for n, _ in hits(body))
    return problems


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[2]
    problems = check_files(repo_files(root), root)
    if "--commits" in argv:
        problems += check_commits(root)
    for p in problems:
        print(p)
    print(f"vocabulary check: {len(problems)} hit(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
