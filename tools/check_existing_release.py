"""Accept an existing PyPI version only after exact package-source verification.

This makes a later GitHub release idempotent after manual trusted publication.
Every wheel/source-package module must equal the immutable checked-out Git tree;
the public registry digests and package identities are independently checked.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from email.parser import BytesParser
from pathlib import Path


def expected_modules(root):
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "src/forecastscope"], cwd=root, text=True
    ).splitlines()
    return {name.removeprefix("src/"): subprocess.check_output(
        ["git", "show", "HEAD:" + name], cwd=root
    ) for name in names}


def verify_metadata(data, version):
    metadata = BytesParser().parsebytes(data)
    if metadata["Name"] != "forecastscope" or metadata["Version"] != version:
        raise ValueError("Published package identity differs from the tagged source")


def verify_artifact(info, payload, version, expected):
    if hashlib.sha256(payload).hexdigest() != info["digests"]["sha256"]:
        raise ValueError("Downloaded artifact differs from its public registry digest")
    if info["packagetype"] == "bdist_wheel":
        if not info["filename"].endswith("-py3-none-any.whl"):
            raise ValueError("A pure Python wheel is required")
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate wheel members")
            modules = {name: archive.read(name) for name in names if name.startswith("forecastscope/")}
            metadata = [name for name in names if name.endswith(".dist-info/METADATA")]
            if len(metadata) != 1:
                raise ValueError("One wheel metadata record is required")
            verify_metadata(archive.read(metadata[0]), version)
    elif info["packagetype"] == "sdist":
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            files = [member for member in archive.getmembers() if member.isfile()]
            names = [member.name for member in files]
            if len(names) != len(set(names)) or len({name.split("/", 1)[0] for name in names}) != 1:
                raise ValueError("Source package members must be unique under one root")
            prefix = names[0].split("/", 1)[0] + "/src/"
            modules = {member.name.removeprefix(prefix): archive.extractfile(member).read()
                       for member in files if member.name.startswith(prefix + "forecastscope/")}
            metadata = [member for member in files if member.name.count("/") == 1
                        and member.name.endswith("/PKG-INFO")]
            if len(metadata) != 1:
                raise ValueError("One source-package metadata record is required")
            verify_metadata(archive.extractfile(metadata[0]).read(), version)
    else:
        raise ValueError("Unsupported distribution kind")
    if modules != expected:
        raise ValueError("Published module roster or bytes differ from the exact tagged Git tree")
    return {"filename": info["filename"], "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload), "exact_module_count": len(modules)}


def read_url(url, timeout=45):
    request = urllib.request.Request(url, headers={"User-Agent": "ForecastScope-publication-verification"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def registry_record(version, require_published):
    """Wait at most sixty seconds only for post-upload registry visibility.

    A preflight404 still means no publication. Network errors, other statuses,
    malformed metadata and artifact/source mismatches are never hidden by retry.
    """
    deadline = time.monotonic() + 60 if require_published else None
    last_error = None
    for attempt in range(13 if require_published else 1):
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            raise ValueError("Required public package version is absent") from last_error
        try:
            url = f"https://pypi.org/pypi/forecastscope/{version}/json"
            payload = read_url(url, timeout=min(45, remaining)) if require_published else read_url(url)
            return json.loads(payload)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            if not require_published:
                return None
            last_error = error
            remaining = deadline - time.monotonic()
            if attempt == 12 or remaining <= 0:
                raise ValueError("Required public package version is absent") from error
            time.sleep(min(5, remaining))
    raise AssertionError("Registry visibility loop exhausted without a result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-output", type=Path)
    parser.add_argument("--require-published", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    if project["name"] != "forecastscope":
        raise ValueError("Only forecastscope publication is supported")
    version = project["version"]
    result = {"package": "forecastscope", "version": version, "published": False}
    record = registry_record(version, args.require_published)
    if record is not None:
        if record["info"]["name"] != "forecastscope" or record["info"]["version"] != version:
            raise ValueError("Public registry identity mismatch")
        files = record["urls"]
        if len(files) != 2 or {file["packagetype"] for file in files} != {"bdist_wheel", "sdist"}:
            raise ValueError("Exactly one pure wheel and one source package are required")
        expected = expected_modules(root)
        rows = [verify_artifact(file, read_url(file["url"]), version, expected) for file in files]
        result.update(published=True, artifacts=rows, exact_module_count=len(expected),
                      source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                                            text=True).strip())
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as output:
            output.write(f"published={str(result['published']).lower()}\n")
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
