"""Raw DICOM upload through the web API (conversion and scene build are stubbed)."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recon.dicom_upload import pick_study, safe_relative  # noqa: E402
from web.app import create_app  # noqa: E402


def test_safe_relative_blocks_escape():
    assert safe_relative("study/series/IM0001").as_posix() == "study/series/IM0001"
    assert safe_relative("..\\..\\evil") is None
    assert safe_relative("C:/windows/x") is None
    assert safe_relative("") is None


def _series(modality, usable=True, thickness=1.0):
    return {"modality": modality, "usable_as_input": usable, "slice_thickness_mm": thickness}


def test_pick_study_prefers_full_set():
    studies = {
        "study_a": {"series": [_series("FLAIR"), _series("T2")]},
        "study_b": {"series": [_series("FLAIR"), _series("T1"), _series("T1c"), _series("T2")]},
    }
    study_id, _payload, summary = pick_study(studies)
    assert study_id == "study_b" and summary["tier"] == "FULL"


def test_dicom_upload_converts_then_builds(tmp_path):
    app = create_app(tmp_path / "outputs", tmp_path / "cases")
    seen = {}

    def fake_convert(source, dest, progress=None):
        files = sorted(p.relative_to(source).as_posix() for p in Path(source).rglob("*") if p.is_file())
        seen["n_files"] = len(files)
        seen["first"] = files[0]
        for name in ("t2f", "t1n", "t1c", "t2w"):
            nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), dest / f"{name}.nii.gz")
        return {"study_id": "study_x", "registration_failed": [], "has_vessels": False, "warnings": []}

    def fake_build(case, **kwargs):
        seen["built"] = Path(case).name
        return {"case_id": Path(case).name}

    import recon.dicom_upload as dicom_upload
    import recon.scene as scene
    import scripts.reconstruct as reconstruct

    originals = (dicom_upload.convert_dicom_to_case, scene.build_scene, reconstruct.default_checkpoint)
    dicom_upload.convert_dicom_to_case = fake_convert
    scene.build_scene = fake_build
    reconstruct.default_checkpoint = lambda: Path("checkpoint.pt")
    try:
        client = app.test_client()
        # More than 1000 parts: a real MRI study is thousands of files.
        data = {"dicom": [(io.BytesIO(b"x" * 8), f"Patient Name/Series{i % 5}/IM{i:05d}") for i in range(1200)]}
        response = client.post("/api/cases", data=data, content_type="multipart/form-data")
        assert response.status_code == 202, response.get_json()
        payload = response.get_json()
        assert payload["case_id"].startswith("study_")
        for _ in range(100):
            if seen.get("built"):
                break
            time.sleep(0.05)
    finally:
        dicom_upload.convert_dicom_to_case, scene.build_scene, reconstruct.default_checkpoint = originals

    assert seen["n_files"] == 1200
    assert seen["first"].startswith("Patient Name/")
    assert seen["built"] == payload["case_id"]
    # Raw DICOM is removed once converted.
    assert not (tmp_path / "cases" / payload["case_id"] / "_dicom_src").exists()
    assert (tmp_path / "cases" / payload["case_id"] / "seg.nii.gz").is_file()
