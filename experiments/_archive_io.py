"""Shared read-only archive accessors and curve recomputation helpers for RARE experiments."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVES_DIR = REPO_ROOT / "replication_archives"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rare.metrics import select_operating_index, two_cost_utility  # noqa: E402


ARCHIVE_SPECS = {
    "primary_30ep": (
        "RARE_IST_R1_30ep_Primary_20261206.zip",
        "ca64a2107b1b1d643d18b4e72d45acabe992cf8610d91d379f850eaf34373e8f",
        "",
    ),
    "outcome": (
        "RARE_R1_outcome_data.zip",
        "578bc5c2cff994ce3320f269dbfa88149273b1fe3f4a9de4fc604aaa69fd8a2c",
        "",
    ),
    "base": (
        "RARE_IST_R1_Replication_Package_20261204.zip",
        "e89a5d7c28f65229d063289d28017b674f13be70d74260c9d5ae956f909cea84",
        "RARE_IST_R1_Replication_Package_20261204/",
    ),
    "addendum": (
        "RARE_IST_R1_Addendum_20261205.zip",
        "79ef028f11b187c3d2c444b4fc99b76996cb422f40766c84945e5610b9da9d6f",
        "RARE_IST_R1_Addendum_20261205/",
    ),
}

EXTERNAL_BASELINES = (
    "TranAD",
    "Domain-BOCPD",
    "MTGFlow",
    "D3R",
    "ACI",
    "CUSUM",
    "Split-conformal",
    "SPRT",
)
ALL_FAMILIES = ("RCAEval", "WADI", "SWaT", "Nezha", "PetShop", "Eadro", "DejaVu", "LEMMA", "GAIA")


def archive_path(key: str) -> Path:
    filename, _, _ = ARCHIVE_SPECS[key]
    path = ARCHIVES_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing replication archive: {path}")
    return path


def verify_archive_sha256(key: str) -> str:
    _, expected, _ = ARCHIVE_SPECS[key]
    path = archive_path(key)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual} != {expected}")
    return actual


def read_archive_csv(key: str, inner_path: str) -> pd.DataFrame:
    _, _, prefix = ARCHIVE_SPECS[key]
    with zipfile.ZipFile(archive_path(key), "r") as zf:
        return pd.read_csv(io.BytesIO(zf.read(prefix + inner_path)))


def read_archive_json(key: str, inner_path: str) -> Any:
    _, _, prefix = ARCHIVE_SPECS[key]
    with zipfile.ZipFile(archive_path(key), "r") as zf:
        return json.loads(zf.read(prefix + inner_path).decode("utf-8"))


def recompute_macro_from_curves(
    curves_df: pd.DataFrame,
    lam: float,
    mu: float,
    protocol: str,
    methods: tuple[str, ...] | list[str] | None = None,
    families: tuple[str, ...] | list[str] = ALL_FAMILIES,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Recompute equal-weight family-first macro U_3 matching the exact R1 protocol.

    - ``own_envelope``: per-seed max over alpha within each family, averaged across seeds then families.
    - ``leave_one_family``: seed-averaged family curves, averaged across the 8 source families with
      tie-breaking by lowest source FPR then smallest nominal alpha, evaluated on the held-out family.
    """

    sub = curves_df[curves_df["family"].isin(families)].copy()
    sub["seed"] = sub["seed"].astype(str)
    alphas = np.sort(sub["alpha"].unique())
    target_methods = list(methods) if methods is not None else sorted(sub["method"].unique())
    fam_list = list(families)
    out: dict[str, float] = {}

    for method in target_methods:
        mdf = sub[sub["method"] == method]
        fam_tensors: dict[str, np.ndarray] = {}
        for fam in fam_list:
            fdf = mdf[mdf["family"] == fam]
            mats = [
                fdf[fdf["seed"] == s].sort_values("alpha")[["JDR", "FPR", "WFR"]].to_numpy(dtype=np.float64)
                for s in sorted(fdf["seed"].unique())
            ]
            fam_tensors[fam] = np.stack(mats, axis=0)

        if protocol == "own_envelope":
            own_vals = []
            for fam in fam_list:
                tr = fam_tensors[fam]
                u = two_cost_utility(tr[:, :, 0], tr[:, :, 1], tr[:, :, 2], lam, mu)
                own_vals.append(float(u.max(axis=1).mean()))
            out[method] = float(np.mean(own_vals))
        elif protocol == "leave_one_family":
            mr = {fam: fam_tensors[fam].mean(axis=0) for fam in fam_list}
            lofo_vals = []
            for target in fam_list:
                src = np.mean([mr[g] for g in fam_list if g != target], axis=0)
                tu = two_cost_utility(src[:, 0], src[:, 1], src[:, 2], lam, mu)
                tied = np.flatnonzero(tu >= tu.max() - float(tol))
                ch = int(min(tied, key=lambda j: (src[j, 1], alphas[j])))
                r = mr[target][ch]
                lofo_vals.append(float(two_cost_utility(r[0], r[1], r[2], lam, mu)))
            out[method] = float(np.mean(lofo_vals))
        else:
            raise ValueError(f"Unsupported protocol: {protocol}")
    return out


def emit_report(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"[{payload['status']}] {payload['experiment_id']}: {payload['title']}")
        for k, v in payload.get("summary", {}).items():
            print(f"  - {k}: {v}")
