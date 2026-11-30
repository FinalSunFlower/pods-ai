#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""Tests for testing dataset version metadata parsing."""

import json
import subprocess

import pytest

from testing_dataset import load_testing_dataset_metadata


def test_loads_semver_from_json(tmp_path):
    """Normalize a JSON dataset version while leaving an omitted tag unset."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps(
            {
                "dataset_version": "1.2.3",
            }
        ),
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "v1.2.3"
    assert metadata.git_tag is None
    assert metadata.warnings == ()


def test_tag_only_derives_normalized_dataset_version(tmp_path):
    """Infer the normalized dataset version from a JSON tag alone."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps({"git_tag": "TestingDataset.v1.2.3"}),
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "v1.2.3"
    assert metadata.git_tag == "TestingDataset.v1.2.3"
    assert metadata.warnings == ()


def test_matching_json_version_and_tag_are_accepted(tmp_path):
    """Accept an explicitly matching JSON dataset version and tag."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps(
            {
                "dataset_version": "1.2.3",
                "git_tag": "TestingDataset.v1.2.3",
            }
        ),
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "v1.2.3"
    assert metadata.git_tag == "TestingDataset.v1.2.3"
    assert metadata.warnings == ()


@pytest.mark.parametrize("version", ["1", "1.2", "01.2.3", "v1.02.3", "latest"])
def test_invalid_json_version_falls_back_without_raising(tmp_path, version):
    """Ignore malformed JSON version declarations without raising."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(json.dumps({"version": version}), encoding="utf-8")

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
    assert any("invalid dataset version" in warning for warning in metadata.warnings)


def test_version_alias_is_used_when_preferred_field_is_invalid(tmp_path):
    """Use the legacy JSON version alias when dataset_version is invalid."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps({"dataset_version": "latest", "version": "1.2.3"}),
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "v1.2.3"
    assert any("invalid dataset version" in warning for warning in metadata.warnings)


def test_reads_dataset_version_column_from_csv(tmp_path):
    """Read the dataset-level version column from a legacy CSV manifest."""
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,NodeName,StartTimestamp,dataset_version\n"
        "resident,rpi_orcasound_lab,2026_01_02_03_04_05_PST,2.1.0\n"
        "transient,rpi_mast_center,2026_01_03_03_04_05_PST,2.1.0\n",
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        manifest_path=manifest_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "v2.1.0"


def test_manifest_normalizes_and_deduplicates_version_prefixes(tmp_path):
    """Treat unprefixed, lowercase, and uppercase versions as equivalent."""
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,dataset_version\nresident,1.2.3\ntransient,v1.2.3\nhumpback,V1.2.3\n",
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        manifest_path=manifest_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "v1.2.3"
    assert metadata.warnings == ()


def test_manifest_rejects_distinct_normalized_versions(tmp_path):
    """Reject a manifest that declares more than one normalized version."""
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,dataset_version\nresident,1.2.3\ntransient,1.2.4\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inconsistent dataset_version"):
        load_testing_dataset_metadata(
            manifest_path=manifest_path,
            allow_head_tag=False,
        )


def test_manifest_rejects_repeated_version_prefix(tmp_path):
    """Reject a repeated version prefix instead of stripping it twice."""
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,dataset_version\nresident,vv1.2.3\n",
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        manifest_path=manifest_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
    assert any(
        "invalid dataset version 'vv1.2.3'" in warning for warning in metadata.warnings
    )


def test_invalid_utf8_json_metadata_is_nonfatal(tmp_path):
    """Report invalid UTF-8 in JSON metadata without raising."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_bytes(b'{"dataset_version":"\xff"}')

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
    assert any(
        "could not read dataset metadata" in warning for warning in metadata.warnings
    )


def test_invalid_utf8_csv_manifest_is_nonfatal(tmp_path):
    """Report invalid UTF-8 in a CSV manifest without raising."""
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_bytes(b"Category\n\xff\n")

    metadata = load_testing_dataset_metadata(
        manifest_path=manifest_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
    assert any(
        "could not read dataset manifest" in warning for warning in metadata.warnings
    )


def test_tag_at_checked_out_commit_supplies_version(tmp_path, monkeypatch):
    """Infer the dataset version from a unique tag attached to repository HEAD."""

    def fake_run(command, **kwargs):
        """Return a synthetic tag listing for the checked-out commit."""
        assert command[-3:] == ["tag", "--points-at", "HEAD"]
        return subprocess.CompletedProcess(
            command, 0, stdout="TestingDataset.v3.4.5\nother-tag\n", stderr=""
        )

    monkeypatch.setattr("testing_dataset.subprocess.run", fake_run)

    metadata = load_testing_dataset_metadata(repo_path=tmp_path)

    assert metadata.dataset_version == "v3.4.5"
    assert metadata.git_tag == "TestingDataset.v3.4.5"


def test_sidecar_rejects_inconsistent_version_and_tag(tmp_path):
    """Raise when a JSON version disagrees with its dataset tag."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps(
            {
                "dataset_version": "1.0.0",
                "git_tag": "TestingDataset.v2.0.0",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match git_tag"):
        load_testing_dataset_metadata(
            metadata_path=metadata_path,
            allow_head_tag=False,
        )


def test_invalid_sidecar_version_with_valid_tag_raises(tmp_path):
    """Reject an invalid explicit version when a valid tag is also declared."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps(
            {
                "dataset_version": "latest",
                "git_tag": "TestingDataset.v1.2.3",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid dataset_version"):
        load_testing_dataset_metadata(
            metadata_path=metadata_path,
            allow_head_tag=False,
        )


def test_sidecar_version_conflicting_with_manifest_tag_raises(tmp_path):
    """Reject a manifest tag that conflicts with the JSON dataset version."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(json.dumps({"dataset_version": "2.0.0"}), encoding="utf-8")
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,git_tag\nresident,TestingDataset.v1.0.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match git_tag"):
        load_testing_dataset_metadata(
            metadata_path=metadata_path,
            manifest_path=manifest_path,
            allow_head_tag=False,
        )


def test_sidecar_version_conflicting_with_manifest_version_raises(tmp_path):
    """Reject conflicting JSON and CSV dataset version declarations."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps({"dataset_version": "2.0.0"}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,dataset_version\nresident,1.0.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inconsistent dataset_version"):
        load_testing_dataset_metadata(
            metadata_path=metadata_path,
            manifest_path=manifest_path,
            allow_head_tag=False,
        )


def test_invalid_sidecar_tag_falls_back_to_manifest_tag(tmp_path):
    """Fall back to a valid manifest tag when the sidecar tag is malformed."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps({"git_tag": "not-a-testing-dataset-tag"}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,git_tag\nresident,TestingDataset.v1.2.3\n",
        encoding="utf-8",
    )

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        manifest_path=manifest_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "v1.2.3"
    assert metadata.git_tag == "TestingDataset.v1.2.3"
    assert any(
        "ignoring invalid dataset git_tag" in warning for warning in metadata.warnings
    )


def test_conflicting_sidecar_and_manifest_tags_raise(tmp_path):
    """Reject different valid dataset tags instead of silently choosing one."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text(
        json.dumps({"git_tag": "TestingDataset.v2.0.0"}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text(
        "Category,git_tag\nresident,TestingDataset.v1.0.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="inconsistent dataset git_tag"):
        load_testing_dataset_metadata(
            metadata_path=metadata_path,
            manifest_path=manifest_path,
            allow_head_tag=False,
        )


def test_legacy_dataset_without_metadata_is_unversioned(tmp_path):
    """Keep datasets without version metadata usable and unversioned."""
    metadata = load_testing_dataset_metadata(
        metadata_path=tmp_path / "missing.json",
        manifest_path=tmp_path / "legacy.csv",
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
    assert metadata.warnings == ()


def test_invalid_metadata_file_is_nonfatal(tmp_path):
    """Report malformed JSON metadata without failing the dataset load."""
    metadata_path = tmp_path / "dataset.json"
    metadata_path.write_text("not json", encoding="utf-8")

    metadata = load_testing_dataset_metadata(
        metadata_path=metadata_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
    assert any(
        "could not read dataset metadata" in warning for warning in metadata.warnings
    )


def test_malformed_manifest_is_nonfatal(tmp_path):
    """Report a malformed CSV manifest without raising."""
    manifest_path = tmp_path / "testing.csv"
    manifest_path.write_text('"unterminated quote', encoding="utf-8")

    metadata = load_testing_dataset_metadata(
        manifest_path=manifest_path,
        allow_head_tag=False,
    )

    assert metadata.dataset_version == "unversioned"
