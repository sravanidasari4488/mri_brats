"""Raw DICOM upload: convert, register, skull-strip, then hand the case to the scene builder.

The web upload used to accept NIfTI only. This module lets the viewer take a raw
hospital DICOM folder, run the same preprocessing the real-patient pipeline uses
(dcm2niix, N4, rigid registration to one 1 mm RAS reference, HD-BET, z-score),
and write the four scans plus the brain mask and any vessel volumes into the case
folder, ready for ``build_scene``.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

# preprocess role -> case-folder name read by recon.io
ROLE_TO_CASE = {
    "flair": "t2f",
    "t1": "t1n",
    "t1c": "t1c",
    "t2": "t2w",
}
EXTRA_FILES = ("brain_mask.nii.gz", "vessels_mra.nii.gz", "vessels_ven.nii.gz")
_PLAIN_NAME = {
    "FLAIR": "FLAIR",
    "T1": "T1",
    "T1c": "T1 with contrast",
    "T2": "T2",
    "flair": "FLAIR",
    "t1": "T1",
    "t1c": "T1 with contrast",
    "t2": "T2",
}


def safe_relative(name: str) -> PurePosixPath | None:
    """Browser-supplied relative path made safe to join under a folder, or None."""
    parts = [p for p in str(name or "").replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." or ":" in p for p in parts):
        return None
    return PurePosixPath(*parts)


def save_dicom_uploads(storages, folder: Path) -> int:
    """Write uploaded DICOM files under ``folder`` keeping their series folders."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = 0
    for storage in storages:
        rel = safe_relative(getattr(storage, "filename", ""))
        if rel is None:
            continue
        target = folder.joinpath(*rel.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        storage.save(target)
        saved += 1
    return saved


def pick_study(studies: dict[str, dict]) -> tuple[str, dict, dict]:
    """The study with the most complete sequence set. Returns (id, payload, summary)."""
    from scripts.inventory_real import summarize_study

    rank = {"FULL": 0, "NO_CONTRAST": 1, "FLAIR_T2_ONLY": 2, "UNUSABLE": 3}
    best = None
    for study_id, payload in studies.items():
        summary = summarize_study(payload.get("series") or [])
        key = (rank.get(summary["tier"], 9), -int(summary["input_series_count"]), study_id)
        if best is None or key < best[0]:
            best = (key, study_id, payload, summary)
    if best is None:
        raise ValueError("No DICOM series were found in the uploaded folder.")
    return best[1], best[2], best[3]


def convert_dicom_to_case(source: Path, dest: Path, *, progress=None) -> dict:
    """Preprocess the DICOM folder ``source`` into case folder ``dest``.

    Raises ``ValueError`` with a plain-language message when the folder cannot be used.
    Returns a small public summary (no names, dates, or source paths).
    """
    from recon.ingest_real import find_dcm2niix, preprocess_study
    from scripts.inventory_real import collect_studies

    def stage(detail: str) -> None:
        if progress is not None:
            progress.set_stage("Loading", detail)

    if find_dcm2niix() is None:
        logger.warning("dcm2niix not found; falling back to SimpleITK for conversion")

    stage("Reading DICOM headers")
    studies, _dupes = collect_studies(source)
    if not studies:
        raise ValueError("No DICOM images were found in the uploaded folder.")
    study_id, payload, summary = pick_study(studies)
    if summary["tier"] != "FULL":
        missing = [name for name in ("FLAIR", "T1", "T1c", "T2") if summary.get(f"has_{name}") != "yes"]
        names = ", ".join(_PLAIN_NAME[name] for name in missing)
        raise ValueError(
            f"This DICOM study is missing: {names}. The model needs FLAIR, T1, T1 with contrast and T2."
        )

    work_root = Path(tempfile.mkdtemp(prefix="dicom_ready_"))
    try:
        stage("Converting, aligning and skull-stripping (takes several minutes)")
        meta = preprocess_study(study_id, payload, out_root=work_root, tier="FULL")
        ready = work_root / study_id / "04_ready"
        for role, case_name in ROLE_TO_CASE.items():
            src = ready / f"{role}.nii.gz"
            if not src.is_file():
                raise ValueError(f"Preprocessing did not produce {_PLAIN_NAME.get(role, role)}.")
            shutil.copy2(src, dest / f"{case_name}.nii.gz")
        for name in EXTRA_FILES:
            src = ready / name
            if src.is_file():
                shutil.copy2(src, dest / name)
        meta_src = ready / "preprocess.json"
        if meta_src.is_file():
            shutil.copy2(meta_src, dest / "preprocess.json")
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    failed = meta.get("registration_failed") or []
    return {
        "study_id": study_id,
        "registration_failed": list(failed),
        "has_vessels": any((dest / name).is_file() for name in EXTRA_FILES[1:]),
        "warnings": (
            [f"Alignment of {', '.join(failed)} was uncertain. Check the overlay before trusting the result."]
            if failed
            else []
        ),
    }
