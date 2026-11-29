"""Replace machine-specific receipt paths with source/install identifiers.

Numeric observations and module digests are preserved. Dependent receipt hash
links are refreshed to the portable bytes. Raw receipt backups, when requested,
must be outside this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def portable(value, field=""):
    if isinstance(value, dict):
        return {portable(key, "key"): portable(item, key) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item, field) for item in value]
    if not isinstance(value, str) or not re.match(r"^[A-Za-z]:[\\/]", value):
        return value
    path = value.replace("\\", "/")
    if "/src/forecastscope/" in path:
        return "source:forecastscope/" + path.split("/src/forecastscope/", 1)[1]
    if "/forecastscope/" in path:
        return "installed:forecastscope/" + path.rsplit("/forecastscope/", 1)[1]
    if field == "isolated_target":
        return "isolated wheel installation"
    raise ValueError(f"Unrecognized absolute receipt path in field {field!r}")


def replace_links(value, mapping):
    if isinstance(value, dict):
        return {key: replace_links(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_links(item, mapping) for item in value]
    return mapping.get(value, value) if isinstance(value, str) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.backup and args.backup.resolve().is_relative_to(root):
        parser.error("Raw receipt backups must be outside the repository")
    original = {path: path.read_bytes() for path in sorted((root / "docs").rglob("*.json"))}
    objects = {path: json.loads(data) for path, data in original.items()}
    current = dict(original)
    history = {path: {digest(data)} for path, data in original.items()}
    for path, obj in list(objects.items()):
        normalized = portable(obj)
        if normalized != obj:
            objects[path] = normalized
            current[path] = (json.dumps(normalized, indent=2, ensure_ascii=True) + "\n").encode()
    for _ in range(len(objects) + 1):
        mapping = {old: digest(current[path]) for path, previous in history.items() for old in previous}
        changed = False
        for path, obj in list(objects.items()):
            history[path].add(digest(current[path]))
            updated = replace_links(obj, mapping)
            if updated != obj:
                objects[path] = updated
                current[path] = (json.dumps(updated, indent=2, ensure_ascii=True) + "\n").encode()
                changed = True
        if not changed:
            break
    else:
        raise ValueError("Receipt hash links did not converge; nothing written")
    changed_paths = [path for path in original if current[path] != original[path]]
    if args.write:
        for path in changed_paths:
            if args.backup:
                backup = args.backup / path.relative_to(root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.write_bytes(original[path])
            path.write_bytes(current[path])
    print(f"Portable receipts: {len(changed_paths)} {'updated' if args.write else 'await normalization'}")
    return 0 if args.write or not changed_paths else 1


if __name__ == "__main__":
    raise SystemExit(main())
