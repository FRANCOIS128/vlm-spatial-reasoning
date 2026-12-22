"""Check staged content and reachable history before publishing this repository."""

import io
import posixpath
import re
import subprocess
import sys
from pathlib import PurePosixPath
from urllib.parse import unquote

from PIL import Image

ALLOWED = {
    ".md",
    ".csv",
    ".json",
    ".jsonl",
    ".png",
    ".svg",
    ".py",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".js",
    ".html",
    ".css",
    ".cff",
}
SPECIAL = {"LICENSE", "Makefile", ".gitignore"}
BLOCK = re.compile(
    r"(?i)(?:\b(?:gh[pousr]_|github_pat_|hf_|sk-)[A-Za-z0-9_-]{18,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}|"
    r"(?:/Users|/home|/private/var|/Volumes)/[\w.-]+/|[A-Z]:\\Users\\|"
    r"(?<![a-z0-9_])u\d{7,9}\b|"
    r"\b[\w.+-]+@(?![\w.-]*noreply\.github\.com)[\w.-]+\.[A-Za-z]{2,}\b|"
    r"https?://[^\s/:]+:[^\s/]+@|"
    r"(?<![\w-])(?:password|api_key|access_token)\s*[:=]\s*[\"'][^\s\"']{6,})"
)
LINKS = re.compile(r"\]\(([^)\n]+)\)")


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def check_text(text: str, name: str) -> None:
    if BLOCK.search(text):
        raise ValueError(f"Review sensitive text in {name}")
    if re.search(r"[\u4e00-\u9fff]", text):
        raise ValueError(f"Review non-English text in {name}")


def validate_blob(path: str, blob: bytes) -> None:
    p = PurePosixPath(path)
    if p.suffix not in ALLOWED and path not in SPECIAL:
        raise ValueError(f"Unexpected artifact type: {path}")
    if (
        any(x.startswith(".") and x not in (".gitignore", ".github") for x in p.parts)
        or len(blob) > 3_000_000
    ):
        raise ValueError(f"Unexpected hidden or large artifact: {path}")
    if p.suffix == ".png":
        with Image.open(io.BytesIO(blob)) as image:
            if image.format != "PNG" or set(image.info) - {"dpi"} or image.getexif():
                raise ValueError(f"Check image metadata: {path}")
            image.load()
    else:
        check_text(blob.decode(), path)


def check_links(pages: dict[str, str], paths: set[str]) -> None:
    for name, body in pages.items():
        for link in LINKS.findall(body):
            ref = link.split("#")[0]
            if not ref or ref.startswith(("https://", "http://")):
                continue
            target = posixpath.normpath(
                posixpath.join(posixpath.dirname(name), unquote(ref))
            )
            if target not in paths and not any(
                x.startswith(target + "/") for x in paths
            ):
                raise ValueError(f"Missing link in {name}: {target}")


def main() -> None:
    objects: dict[str, set[str]] = {}
    staged = {}
    for line in git("ls-files", "--stage", "-z").decode().split("\0"):
        if not line:
            continue
        meta, path = line.split("\t", 1)
        mode, oid, stage = meta.split()
        if mode not in {"100644", "100755"} or stage != "0":
            raise ValueError(f"Unexpected index mode or merge conflict: {path}")
        objects.setdefault(oid, set()).add(path)
        staged[path] = oid
    commits = git("rev-list", "--all").decode().splitlines()
    for sha in commits:
        check_text(git("show", "-s", "--format=%an %ae %cn %ce %B", sha).decode(), sha)
        for line in git("ls-tree", "-rz", sha).decode().split("\0"):
            if line:
                meta, path = line.split("\t", 1)
                mode, kind, oid = meta.split()
                if mode not in {"100644", "100755"} or kind != "blob":
                    raise ValueError("Unexpected historical object")
                objects.setdefault(oid, set()).add(path)
    if not staged:
        sys.exit("No files in index")
    blobs = subprocess.check_output(
        ["git", "cat-file", "--batch"],
        input="".join(oid + "\n" for oid in objects).encode(),
    )
    stream = io.BytesIO(blobs)
    pages = {}
    for oid, names in objects.items():
        sha, kind, length = stream.readline().decode().split()
        if sha != oid or kind != "blob":
            raise ValueError("Object mismatch")
        blob = stream.read(int(length))
        stream.read(1)
        for name in names:
            validate_blob(name, blob)
            if name.endswith(".md") and staged.get(name) == oid:
                pages[name] = blob.decode()
    check_links(pages, set(staged))
    print(
        f"Checked {len(staged)} index entries, {len(commits)} commits and {len(objects)} distinct blobs."
    )


if __name__ == "__main__":
    main()
