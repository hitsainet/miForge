"""The weights identity, one serializer from the manifest only  (024 FR-024.2, FR-024.5).

Every artifact is produced by a **real writer** (F5's checkpoint writer, F8's adapter save, the
merged-checkpoint fixture) or is the committed fixture, so the manifest the serializer reads is
one a writer published - not a dict agreeing with the test by construction.

M1 lives in ``tests/integration/test_identity_routes.py::test_value_is_the_manifests``: it
plants an index row that disagrees with its manifest and proves the served identity is the
manifest's.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.errors import Refusal
from services import weights_identity
from tests.support import tree as forest

FIXTURE = Path(__file__).resolve().parents[3] / "docs/schemas/examples/weights-identity"


def _manifest(directory: Path, name: str = "manifest.json") -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((directory / name).read_text("utf-8"))
    return loaded


class TestTheFourKinds:
    def test_a_checkpoint_from_the_committed_fixture(self) -> None:
        identity = weights_identity.identity_for_checkpoint(FIXTURE / "checkpoint")
        manifest = _manifest(FIXTURE / "checkpoint")
        assert identity["origin"] == "checkpoint"
        assert identity["weights_sha256"] == manifest["weights_sha256"]
        assert identity["repo_id"] == manifest["base_model"]
        assert identity["dtype"] == "bfloat16"
        assert identity["base"] is None
        assert identity["commits_since_load"] == 0
        assert identity["revision"] is None
        assert identity["unrecorded"]["revision"] == "revision_unrecorded"
        assert identity["quantization"] is None
        assert identity["unrecorded"]["quantization"] == "unquantized"
        assert set(identity) == set(weights_identity.FIELDS)

    def test_an_adapter_on_a_hub_base_reads_revision_unrecorded(self) -> None:
        """PD-024-5: a Hub base's revision is in no manifest; null with its reason, never a
        guessed revision."""
        identity = weights_identity.identity_for_adapter(FIXTURE / "adapter")
        manifest = _manifest(FIXTURE / "adapter", "adapter_manifest.json")
        assert identity["origin"] == "adapter"
        assert identity["weights_sha256"] == manifest["weights_sha256"]
        assert identity["base"] == {
            "repo_id": manifest["base"]["name"],
            "revision": None,
            "manifest_sha256": None,
        }
        assert identity["unrecorded"]["base.revision"] == "revision_unrecorded"

    def test_an_adapter_on_a_saved_checkpoint_names_its_manifest_hash(self, tmp_path: Path) -> None:
        base = forest.root_checkpoint(tmp_path, run_id="run-base", step=10)
        document = forest.adapter(tmp_path, base=base, run_id="run-ad", step=5)
        from training.runtypes.adapters import paths as adapter_paths

        identity = weights_identity.identity_for_adapter(
            adapter_paths.adapter_dir("run-ad", 5, root=tmp_path)
        )
        assert identity["base"]["repo_id"] == base.name
        assert identity["base"]["manifest_sha256"] == document["base"]["manifest_sha256"]
        assert identity["base"]["manifest_sha256"] is not None
        # A checkpoint base is named by its manifest hash: its revision does not apply.
        assert "base.revision" not in identity["unrecorded"]
        assert identity["weights_sha256"] == document["weights_sha256"]

    def test_a_merged_checkpoint_reads_origin_merge(self, tmp_path: Path) -> None:
        base = forest.root_checkpoint(tmp_path, run_id="run-base", step=10)
        document = forest.adapter(tmp_path, run_id="run-ad", step=5)
        merged = forest.merged_checkpoint(tmp_path, base=base, adapter_document=document)
        identity = weights_identity.identity_for_checkpoint(merged.directory)
        assert identity["origin"] == "merge"
        assert identity["weights_sha256"] == merged.manifest["weights_sha256"]
        assert identity["weights_sha256"] != base.manifest["weights_sha256"]

    def test_an_attached_run_counts_commits_and_carries_no_hash(self) -> None:
        """FR-024.5: the scripted status count, and no ``weights_sha256`` at all."""
        status = {
            "resident_model": "LFM2-1.2B",
            "manifest_sha256": "a" * 64,
            "steps_since_load": 3,
            "attached": True,
        }
        identity = weights_identity.identity_for_attached(status)
        assert identity is not None
        assert identity["origin"] == "miserver_resident"
        assert identity["commits_since_load"] == 3
        assert identity["weights_sha256"] is None
        assert identity["unrecorded"]["weights_sha256"] == "counted_not_hashed"
        assert identity["base"] == {
            "repo_id": "LFM2-1.2B",
            "revision": None,
            "manifest_sha256": "a" * 64,
        }

    def test_an_attached_record_from_before_024_says_the_count_was_not_recorded(self) -> None:
        identity = weights_identity.identity_for_attached({"resident_model": "LFM2-1.2B"})
        assert identity is not None
        assert identity["commits_since_load"] is None
        assert identity["unrecorded"]["commits_since_load"] == "commits_not_recorded"

    @pytest.mark.parametrize("sent", [True, False, "3", 2.0])
    def test_a_count_that_is_not_an_integer_is_not_recorded(self, sent: object) -> None:
        """``True`` is an ``int`` in Python: a boolean read as a count would compare as 1 (024
        review, MA8)."""
        identity = weights_identity.identity_for_attached(
            {"resident_model": "LFM2-1.2B", "steps_since_load": sent}
        )
        assert identity is not None
        assert identity["commits_since_load"] is None
        assert identity["unrecorded"]["commits_since_load"] == "commits_not_recorded"

    def test_no_observation_is_no_identity(self) -> None:
        assert weights_identity.identity_for_attached(None) is None
        assert weights_identity.identity_for_attached({"resident_model": None}) is None


class TestNothingIsDefaulted:
    @pytest.mark.parametrize("field", ["weights_sha256", "base_model", "merged_adapter"])
    def test_a_missing_manifest_field_refuses_by_name(self, field: str) -> None:
        doc = _manifest(FIXTURE / "checkpoint")
        del doc[field]
        with pytest.raises(Refusal) as caught:
            weights_identity.identity_from_checkpoint_manifest(doc, dtype=None)
        assert caught.value.code == "weights_identity_unreadable"
        assert caught.value.details is not None
        assert caught.value.details["field"] == field

    def test_no_dtype_is_null_with_its_reason_never_bfloat16(self, tmp_path: Path) -> None:
        published = forest.root_checkpoint(tmp_path)
        identity = weights_identity.identity_for_checkpoint(published.directory)
        assert identity["dtype"] is None
        assert identity["unrecorded"]["dtype"] == "dtype_unrecorded"


class TestCanonicalBytes:
    def test_sorted_keys_no_whitespace_and_a_trailing_newline(self) -> None:
        raw = weights_identity.canonical({"b": 1, "a": None})
        assert raw == b'{"a":null,"b":1}\n'


class TestCompare:
    """The cases file's four rules, in order. The vendored cases file runs every case in
    ``tests/contract/test_identity_cases.py``; these pin the rules themselves."""

    def _hub(self, **changes: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "repo_id": "meta-llama/Llama-3.1-8B",
            "revision": "c" * 40,
            "quantization": "BF16",
            "dtype": "bfloat16",
            "origin": "hub",
            "weights_sha256": None,
            "base": None,
            "commits_since_load": 0,
            "unrecorded": {"weights_sha256": "hub_identified_by_revision"},
        }
        base.update(changes)
        return base

    def test_equal_identities_match(self) -> None:
        assert weights_identity.compare(self._hub(), self._hub()) == {
            "check": "match",
            "changed": [],
        }

    def test_an_absent_lens_identity_is_not_checked_never_match(self) -> None:
        assert weights_identity.compare(None, self._hub())["check"] == "not_checked"

    def test_a_hole_in_the_lens_is_not_checked(self) -> None:
        lens = self._hub(revision=None)
        assert weights_identity.compare(lens, self._hub())["check"] == "not_checked"

    def test_instantiated_weights_are_not_checked_before_any_field_compare(self) -> None:
        current = self._hub(origin=None, repo_id="x", unrecorded={"origin": "instantiated"})
        assert weights_identity.compare(self._hub(), current) == {
            "check": "not_checked",
            "changed": [],
        }

    def test_differing_fields_are_stale_and_named(self) -> None:
        current = self._hub(commits_since_load=3, dtype="float16")
        assert weights_identity.compare(self._hub(), current) == {
            "check": "stale",
            "changed": ["dtype", "commits_since_load"],
        }

    def test_a_miforge_lens_is_identified_by_its_weights_not_its_revision(self) -> None:
        """Rule 1's identifying tier follows the origin: a checkpoint's null revision is not a
        hole, its null weights hash is."""
        golden = json.loads((FIXTURE / "expected-identity.json").read_text("utf-8"))
        lens = golden["checkpoint"]
        assert lens["revision"] is None
        assert weights_identity.compare(lens, lens) == {"check": "match", "changed": []}
        assert weights_identity.compare({**lens, "weights_sha256": None}, lens)["check"] == (
            "not_checked"
        )

    @pytest.mark.parametrize("tier", ["repo_id", "origin", "dtype"])
    def test_each_lens_tier_null_is_not_checked(self, tier: str) -> None:
        assert weights_identity.compare(self._hub(**{tier: None}), self._hub())["check"] == (
            "not_checked"
        )

    def test_a_null_quantization_is_not_a_hole_it_compares(self) -> None:
        lens = self._hub(quantization=None)
        assert weights_identity.compare(lens, self._hub()) == {
            "check": "stale",
            "changed": ["quantization"],
        }

    def test_a_null_count_reads_as_zero(self) -> None:
        current = self._hub(commits_since_load=None)
        assert weights_identity.compare(self._hub(), current)["check"] == "match"

    def test_the_fixture_checkpoint_against_its_base_is_stale(self) -> None:
        golden = json.loads((FIXTURE / "expected-identity.json").read_text("utf-8"))
        result = weights_identity.compare(golden["checkpoint"], golden["adapter"])
        assert result["check"] == "stale"
