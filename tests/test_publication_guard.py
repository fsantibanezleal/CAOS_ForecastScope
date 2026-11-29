"""Exercise actual release-source and existing-publication admission boundaries."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import subprocess
import sys
import tarfile
import textwrap
import urllib.error
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("existing_publication", ROOT / "tools/check_existing_release.py")
PUBLICATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PUBLICATION)


def git(folder, *arguments):
    return subprocess.check_output(["git", *arguments], cwd=folder, text=True).strip()


def release_repository(folder, name="forecastscope", version="0.1.5"):
    folder.mkdir()
    git(folder, "init", "-b", "main")
    git(folder, "config", "user.name", "Publication fixture")
    git(folder, "config", "user.email", "fixture@example.invalid")
    (folder / "VERSION").write_text("0.01.005\n", encoding="utf-8")
    (folder / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\n', encoding="utf-8"
    )
    package = folder / "src/forecastscope"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "0.1.5"\n', encoding="utf-8")
    git(folder, "add", "VERSION", "pyproject.toml", "src")
    git(folder, "commit", "-m", "Publication fixture")
    git(folder, "tag", "v0.01.005")
    git(folder, "update-ref", "refs/remotes/origin/main", "HEAD")
    return folder


def actual_source_guard(folder, *, tag="v0.01.005", branch="refs/heads/main", event="workflow_dispatch"):
    workflow = (ROOT / ".github/workflows/publish-pypi.yml").read_text(encoding="utf-8")
    source = workflow.split("          python - <<'PY'\n", 1)[1].split("          PY\n", 1)[0]
    env = dict(os.environ, RELEASE_TAG=tag, GITHUB_REF=branch, GITHUB_EVENT_NAME=event)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(source)], cwd=folder,
                          env=env, capture_output=True, text=True)


@pytest.mark.parametrize("event,branch", [("workflow_dispatch", "refs/heads/main"),
                                          ("release", "refs/tags/v0.01.005")])
def test_real_current_tag_is_accepted_for_manual_and_later_release(tmp_path, event, branch):
    result = actual_source_guard(release_repository(tmp_path / "repo"), event=event, branch=branch)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("options", [{"tag": "main"}, {"branch": "refs/heads/develop"}])
def test_actual_guard_refuses_non_tag_or_wrong_dispatch_branch(tmp_path, options):
    assert actual_source_guard(release_repository(tmp_path / "repo"), **options).returncode != 0


@pytest.mark.parametrize("name,version", [("other-package", "0.1.5"), ("forecastscope", "0.1.4")])
def test_actual_guard_refuses_wrong_package_or_version(tmp_path, name, version):
    folder = release_repository(tmp_path / "repo", name, version)
    assert actual_source_guard(folder).returncode != 0


def test_actual_guard_refuses_older_tag_after_main_version_advances(tmp_path):
    folder = release_repository(tmp_path / "repo")
    (folder / "VERSION").write_text("0.01.006\n", encoding="utf-8")
    git(folder, "commit", "-am", "Later version")
    git(folder, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(folder, "checkout", "v0.01.005")
    assert actual_source_guard(folder).returncode != 0


def test_actual_guard_refuses_tag_outside_promoted_main(tmp_path):
    folder = release_repository(tmp_path / "repo")
    (folder / "README.md").write_text("Not promoted to main\n", encoding="utf-8")
    git(folder, "add", "README.md")
    git(folder, "commit", "-m", "Unpromoted fixture commit")
    git(folder, "update-ref", "refs/tags/v0.01.005", "HEAD")
    result = actual_source_guard(folder)
    assert result.returncode != 0


def artifact(kind, modules, *, version="0.1.5", name="forecastscope"):
    buffer = io.BytesIO()
    metadata = f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n\n".encode()
    if kind == "bdist_wheel":
        with zipfile.ZipFile(buffer, "w") as archive:
            for path, data in modules.items():
                archive.writestr(path, data)
            archive.writestr("forecastscope-0.1.5.dist-info/METADATA", metadata)
        filename = "forecastscope-0.1.5-py3-none-any.whl"
    else:
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            entries = {"forecastscope-0.1.5/src/" + path: data for path, data in modules.items()}
            entries["forecastscope-0.1.5/PKG-INFO"] = metadata
            for path, data in entries.items():
                member = tarfile.TarInfo(path)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        filename = "forecastscope-0.1.5.tar.gz"
    payload = buffer.getvalue()
    return {"filename": filename, "packagetype": kind,
            "digests": {"sha256": hashlib.sha256(payload).hexdigest()}}, payload


@pytest.mark.parametrize("kind", ["bdist_wheel", "sdist"])
def test_existing_distribution_requires_exact_source_modules(kind):
    expected = {"forecastscope/__init__.py": b'__version__ = "0.1.5"\n',
                "forecastscope/api.py": b"def forecast(): pass\n"}
    info, payload = artifact(kind, expected)
    assert PUBLICATION.verify_artifact(info, payload, "0.1.5", expected)["exact_module_count"] == 2


@pytest.mark.parametrize("kind", ["bdist_wheel", "sdist"])
@pytest.mark.parametrize("change", ["different-bytes", "missing", "extra", "wrong-version", "wrong-name"])
def test_existing_version_cannot_skip_a_mismatched_publication(kind, change):
    expected = {"forecastscope/__init__.py": b'__version__ = "0.1.5"\n'}
    modules = dict(expected)
    if change == "different-bytes":
        modules["forecastscope/__init__.py"] = b"different source\n"
    elif change == "missing":
        modules.clear()
    elif change == "extra":
        modules["forecastscope/unexpected.py"] = b"unexpected\n"
    info, payload = artifact(kind, modules, version="0.1.4" if change == "wrong-version" else "0.1.5",
                             name="other-package" if change == "wrong-name" else "forecastscope")
    with pytest.raises(ValueError):
        PUBLICATION.verify_artifact(info, payload, "0.1.5", expected)


def test_registry_digest_mismatch_is_rejected():
    expected = {"forecastscope/__init__.py": b"source\n"}
    info, payload = artifact("bdist_wheel", expected)
    info["digests"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="registry digest"):
        PUBLICATION.verify_artifact(info, payload, "0.1.5", expected)


@pytest.mark.parametrize("state", ["exact", "different-wheel", "missing", "lookup-failure"])
def test_actual_existing_publication_decision_does_not_blindly_skip_or_upload(tmp_path, monkeypatch, state):
    import json

    folder = release_repository(tmp_path / "repo")
    expected = PUBLICATION.expected_modules(folder)
    wheel_modules = ({"forecastscope/__init__.py": b"wrong source\n"}
                     if state == "different-wheel" else expected)
    wheel, wheel_payload = artifact("bdist_wheel", wheel_modules)
    sdist, sdist_payload = artifact("sdist", expected)
    wheel["url"], sdist["url"] = "https://example.invalid/wheel", "https://example.invalid/source"
    record = {"info": {"name": "forecastscope", "version": "0.1.5"}, "urls": [wheel, sdist]}

    def read(url, **_kwargs):
        if url.endswith("/json"):
            if state in ("missing", "lookup-failure"):
                raise urllib.error.HTTPError(url, 404 if state == "missing" else 503, "fixture", {}, None)
            return json.dumps(record).encode()
        return wheel_payload if url.endswith("/wheel") else sdist_payload

    output = tmp_path / "github-output"
    monkeypatch.setattr(PUBLICATION, "__file__", str(folder / "tools/check_existing_release.py"))
    monkeypatch.setattr(PUBLICATION, "read_url", read)
    def unexpected_wait(_seconds):
        raise AssertionError("This admission failure must not be retried")
    monkeypatch.setattr(PUBLICATION, "time", SimpleNamespace(
        monotonic=PUBLICATION.time.monotonic, sleep=unexpected_wait))
    arguments = ["check_existing_release.py", "--github-output", str(output)]
    if state == "different-wheel":
        arguments.append("--require-published")
    monkeypatch.setattr(sys, "argv", arguments)
    if state in ("different-wheel", "lookup-failure"):
        with pytest.raises(ValueError if state == "different-wheel" else urllib.error.HTTPError):
            PUBLICATION.main()
        assert not output.exists()
    else:
        PUBLICATION.main()
        assert output.read_text(encoding="utf-8") == f"published={str(state == 'exact').lower()}\n"


@pytest.mark.parametrize("misses", [0, 1, 11])
def test_post_upload_visibility_waits_only_until_public_json_is_ready(monkeypatch, misses):
    calls = []
    waits = []
    clock = [0]

    def read(url, **kwargs):
        assert 0 < kwargs["timeout"] <= 60 - clock[0]
        calls.append(url)
        if len(calls) <= misses:
            raise urllib.error.HTTPError(url, 404, "not visible yet", {}, None)
        return b'{"visible":true}'

    def wait(seconds):
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(PUBLICATION, "read_url", read)
    monkeypatch.setattr(PUBLICATION, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=wait))
    assert PUBLICATION.registry_record("0.1.5", True) == {"visible": True}
    assert len(calls) == misses + 1
    assert waits == [5] * misses


def test_post_upload_visibility_budget_stops_at_sixty_seconds(monkeypatch):
    calls = []
    waits = []
    clock = [0]

    def read(url, **_kwargs):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "not visible", {}, None)

    def wait(seconds):
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(PUBLICATION, "read_url", read)
    monkeypatch.setattr(PUBLICATION, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=wait))
    with pytest.raises(ValueError, match="absent"):
        PUBLICATION.registry_record("0.1.5", True)
    assert len(calls) == 12 and sum(waits) == clock[0] == 60


@pytest.mark.parametrize("status", [403, 429, 503])
def test_other_registry_errors_fail_without_a_visibility_retry(monkeypatch, status):
    calls = []
    waits = []

    def read(url, **_kwargs):
        calls.append(url)
        raise urllib.error.HTTPError(url, status, "other error", {}, None)

    monkeypatch.setattr(PUBLICATION, "read_url", read)
    monkeypatch.setattr(PUBLICATION, "time", SimpleNamespace(
        monotonic=PUBLICATION.time.monotonic, sleep=waits.append))
    with pytest.raises(urllib.error.HTTPError):
        PUBLICATION.registry_record("0.1.5", True)
    assert len(calls) == 1 and not waits


def test_registry_request_time_consumes_the_same_visibility_budget(monkeypatch):
    clock = [0]
    calls = []

    def read(url, timeout):
        assert timeout <= 60 - clock[0]
        calls.append(url)
        clock[0] += 10
        raise urllib.error.HTTPError(url, 404, "slow not-found response", {}, None)

    monkeypatch.setattr(PUBLICATION, "read_url", read)
    monkeypatch.setattr(PUBLICATION, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    with pytest.raises(ValueError, match="absent"):
        PUBLICATION.registry_record("0.1.5", True)
    assert len(calls) == 4 and clock[0] == 60
