#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""Testing dataset version metadata helpers."""

import csv
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


_SEMVER = re.compile(
    r"^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    r"(?:-(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_DATASET_TAG = re.compile(r"^TestingDataset\.v(?P<version>.+)$")


@dataclass(frozen=True)
class TestingDatasetMetadata:
    """Version metadata for an evaluation dataset."""

    dataset_version: str = "unversioned"
    git_tag: Optional[str] = None
    warnings: tuple[str, ...] = ()


def _normalize_version(value: Any) -> Optional[str]:
    """Normalize a semantic version, returning ``None`` when it is invalid."""
    if not isinstance(value, str):
        return None
    version = value.strip()
    if version[:1].lower() == "v":
        version = version[1:]
    if not _SEMVER.fullmatch(version):
        return None
    return f"v{version}"


def _as_values(value: Any) -> tuple[str, ...]:
    """Convert a scalar or collection of strings into unique nonblank values."""
    if isinstance(value, str):
        candidates = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        candidates = value
    else:
        return ()
    return tuple(
        dict.fromkeys(
            item.strip()
            for item in candidates
            if isinstance(item, str) and item.strip()
        )
    )


def _field_values(data: dict[str, Any], *names: str) -> tuple[str, ...]:
    """Return the first populated metadata field from the supplied aliases."""
    for name in names:
        if name in data:
            values = _as_values(data[name])
            if values:
                return values
    return ()


def _read_json_metadata(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Read a JSON sidecar and return nonfatal diagnostics for invalid input."""
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {}, [f"could not read dataset metadata {path}: {exc}"]
    if not isinstance(data, dict):
        return {}, [f"dataset metadata {path} must contain a JSON object"]
    return data, []


def _normalized_csv_header(header: Optional[str]) -> str:
    """Normalize a CSV header for punctuation-insensitive matching."""
    if not header:
        return ""
    return re.sub(r"[^a-z0-9]", "", header.lower())


def _read_manifest_metadata(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Read supported dataset version and tag columns from a CSV manifest."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, strict=True)
            versions: list[str] = []
            tags: list[str] = []
            for row in reader:
                values = {
                    _normalized_csv_header(key): value for key, value in row.items()
                }
                versions.extend(_as_values(values.get("datasetversion")))
                tags.extend(_as_values(values.get("gittag")))
    except (OSError, UnicodeError, csv.Error) as exc:
        return {}, [f"could not read dataset manifest {path}: {exc}"]
    return {
        "dataset_version": tuple(dict.fromkeys(versions)),
        "git_tag": tuple(dict.fromkeys(tags)),
    }, []


def _tag_version(tag: Any) -> Optional[str]:
    """Extract and normalize a semantic version from a dataset tag."""
    if not isinstance(tag, str):
        return None
    match = _DATASET_TAG.fullmatch(tag.strip())
    if not match:
        return None
    return _normalize_version(match.group("version"))


def _tag_at_head(repo_path: Optional[Path]) -> Optional[str]:
    """Return the unique valid testing dataset tag attached to repository HEAD."""
    command = ["git"]
    if repo_path is not None:
        command.extend(("-C", str(repo_path)))
    command.extend(("tag", "--points-at", "HEAD"))
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    tags = [
        tag.strip()
        for tag in result.stdout.splitlines()
        if _tag_version(tag.strip()) is not None
    ]
    return tags[0] if len(tags) == 1 else None


def load_testing_dataset_metadata(
    metadata_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    repo_path: Optional[Path] = None,
    allow_head_tag: bool = True,
) -> TestingDatasetMetadata:
    """Load optional metadata without making legacy dataset inputs fail.

    JSON sidecar and CSV manifest declarations are checked for consistency. A
    semantic dataset tag at the checked-out commit is used when metadata has
    no version or tag.

    Args:
        metadata_path: Optional JSON sidecar path.
        manifest_path: Optional CSV manifest path.
        repo_path: Repository path used to inspect tags at the current commit.
        allow_head_tag: Whether to use an exact dataset tag on the current commit.

    Returns:
        Parsed metadata, using ``unversioned`` when no valid version is found.

    Raises:
        ValueError: If explicit version or tag declarations conflict.
    """
    warnings: list[str] = []
    metadata: dict[str, Any] = {}
    manifest: dict[str, Any] = {}

    if metadata_path is not None and metadata_path.exists():
        metadata, read_warnings = _read_json_metadata(metadata_path)
        warnings.extend(read_warnings)
    if manifest_path is not None and manifest_path.exists():
        manifest, read_warnings = _read_manifest_metadata(manifest_path)
        warnings.extend(read_warnings)

    declared_versions = (
        *_field_values(metadata, "dataset_version"),
        *_field_values(metadata, "version"),
        *manifest.get("dataset_version", ()),
    )
    normalized_versions: list[str] = []
    invalid_versions: list[str] = []
    for declared_version in declared_versions:
        normalized_version = _normalize_version(declared_version)
        if normalized_version is None:
            invalid_versions.append(declared_version)
            warnings.append(
                f"ignoring invalid dataset version {declared_version!r}; "
                "expected semantic version MAJOR.MINOR.PATCH"
            )
        elif normalized_version not in normalized_versions:
            normalized_versions.append(normalized_version)
    if len(normalized_versions) > 1:
        raise ValueError(
            f"inconsistent dataset_version declarations: {normalized_versions}"
        )
    version = normalized_versions[0] if normalized_versions else None

    declared_tags = (
        *_field_values(metadata, "git_tag"),
        *manifest.get("git_tag", ()),
    )
    valid_tags: list[tuple[str, str]] = []
    for candidate in declared_tags:
        candidate_version = _tag_version(candidate)
        if candidate_version is None:
            warnings.append(
                f"ignoring invalid dataset git_tag {candidate!r}; "
                "expected TestingDataset.v<semver>"
            )
        else:
            valid_tags.append((candidate, candidate_version))
    tagged_versions = tuple(dict.fromkeys(value for _, value in valid_tags))
    if len(tagged_versions) > 1:
        raise ValueError(
            f"inconsistent dataset git_tag declarations: {tagged_versions}"
        )

    tag = valid_tags[0][0] if valid_tags else None
    tagged_version = tagged_versions[0] if tagged_versions else None
    if invalid_versions and tagged_version is not None:
        raise ValueError(
            f"invalid dataset_version declaration cannot be checked against git_tag {tag}: "
            f"{invalid_versions}"
        )
    if version is not None and tagged_version is not None and version != tagged_version:
        raise ValueError(
            f"dataset_version {version} does not match git_tag {tag} "
            f"(version {tagged_version})"
        )
    if version is None and tagged_version is not None:
        version = tagged_version
    elif version is None and allow_head_tag:
        tag = _tag_at_head(repo_path)
        version = _tag_version(tag)

    return TestingDatasetMetadata(
        dataset_version=version or "unversioned",
        git_tag=tag,
        warnings=tuple(warnings),
    )
