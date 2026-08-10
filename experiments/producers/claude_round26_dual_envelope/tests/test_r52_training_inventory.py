from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r52_gru_quantile import build_training_inventory, valid_export  # noqa: E402


def _context(path: Path, stream_id: str, length: int = 12) -> None:
    np.savez(
        path,
        meta_json=json.dumps(
            {
                "stream_id": stream_id,
                "dataset_family": "FamilyA",
                "gate_seed": 42,
            }
        ),
        T=length,
    )


def _export(path: Path, stream_id: str, length: int = 12, seed: int = 42) -> None:
    np.savez(
        path,
        meta_json=json.dumps(
            {
                "stream_id": stream_id,
                "dataset_family": "FamilyA",
                "training_seed": seed,
                "baseline": "r52",
            }
        ),
        ratio_gru64=np.zeros(length, dtype=np.float32),
        ratio_linqr=np.ones(length, dtype=np.float32),
    )


def test_valid_export_requires_both_full_length_seed_42_scores(tmp_path: Path) -> None:
    path = tmp_path / "stream-a__r52.npz"
    _export(path, "stream-a")
    assert valid_export(path, "stream-a", 12, 42)
    assert not valid_export(path, "stream-a", 13, 42)
    assert not valid_export(path, "stream-a", 12, 43)

    np.savez(
        path,
        meta_json=json.dumps({"stream_id": "stream-a", "gate_seed": 42}),
        ratio_gru64=np.zeros(12),
    )
    assert not valid_export(path, "stream-a", 12, 42)


def test_inventory_reuses_valid_exports_and_limits_only_missing_work(
    tmp_path: Path,
) -> None:
    contexts = tmp_path / "contexts"
    output = tmp_path / "output"
    old = tmp_path / "old"
    contexts.mkdir()
    output.mkdir()
    old.mkdir()
    entries = []
    for stream_id in ("stream-a", "stream-b", "stream-c", "stream-d"):
        relative = f"{stream_id}.npz"
        _context(contexts / relative, stream_id)
        entries.append(
            {
                "stream_id": stream_id,
                "relative_path": relative,
                "dataset_family": "FamilyA",
                "T": 12,
            }
        )
    _export(old / "stream-a__r52.npz", "stream-a")
    _export(output / "stream-b__r52.npz", "stream-b")
    _export(old / "stream-c__r52.npz", "stream-c", length=11)

    inventory, selected = build_training_inventory(
        contexts=contexts,
        output=output,
        skip_dirs=(old,),
        entries=entries,
        seed=42,
        limit=1,
    )

    assert inventory["expected"] == 4
    assert inventory["reused_external"] == 1
    assert inventory["resumed_output"] == 1
    assert inventory["missing_total"] == 2
    assert inventory["selected_for_training"] == 1
    assert [item["stream_id"] for item in selected] == ["stream-c"]
