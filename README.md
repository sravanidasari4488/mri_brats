# 3D Brain Tumour Reconstruction & Risk Analysis

From a raw brain MRI to an interactive 3D scene: the tumour is segmented, placed among brain structures and blood vessels, measured, and shown in a browser.

Final-year capstone, Vellore Institute of Technology (Andhra Pradesh), Amaravati. Guide: Dr. Pichhika Hari Chandana.

**Team:** Sravani Dasari · Sai Venkat Abhinav Gadde · Kuruva Gayathri · Poola Shaik Shagufta Raihaan

> **Research prototype. Not a medical device and not clinically validated.** Do not use it for diagnosis or treatment decisions. Outputs on real patient scans have not been reviewed by a radiologist.

---

## What it does

| Stage | What happens |
| --- | --- |
| **Input** | Four MRI sequences (FLAIR, T1, T1 with contrast, T2) as raw DICOM or NIfTI. Optional MRA / venography for vessels. |
| **Prepare** | Series inventory and conversion (dcm2niix), resampling to 1 mm, N4 bias correction, rigid registration (ANTs) to the thinnest 3D T1, skull stripping (HD-BET), z-score normalisation. |
| **Tumour AI** | 3D SegResNet (MONAI) outputs three nested regions: whole tumour (WT), tumour core (TC) and enhancing tumour (ET). Sliding-window inference with flip test-time augmentation. |
| **Clean-up** | Per-region probability thresholds and a minimum component size remove false blobs. |
| **Context** | Lobes, cortex and deep nuclei (SynthSeg, or the MNI atlas as a fallback). White-matter tracts (JHU atlas). Vessels from MRA / venography. |
| **3D scene** | Marching cubes + Taubin smoothing give meshes. Volume is measured by voxel counting and cross-checked against the ABC/2 estimate. |
| **Web atlas** | `scene.glb` + `manifest.json` are served by Flask and shown in a three.js viewer: rotate, hide layers, slice views, search, guided tour, case gallery. Upload a raw DICOM folder or NIfTI files and a scene is built. |

Anatomy and tracts come from either the patient's own scan (SynthSeg) or an atlas warped to the patient. Each scene's `manifest.json` records which method was used, and the viewer labels it.

## Results

All figures below are on 60 held-out BraTS 2020 cases (split: 289 train / 20 validation / 60 test, seed 42).

| Metric | WT | TC | ET |
| --- | --- | --- | --- |
| Dice | 0.871 | 0.716 | 0.633 |
| HD95 (mm) | 8.97 | 13.45 | 14.02 |

- **Post-processing:** false lesions 863 → 97 (−89%); mean Dice 0.765 → 0.777; precision 0.735 → 0.787; HD95 14.7 → 11.6 mm. Recall falls from 0.857 to 0.811. Small real lesions are sometimes removed along with the noise.
- **Volume:** voxel-count volume agrees with ground truth at ICC 0.93 (bias −2.6 mL, median error 5.85 mL). The ABC/2 ellipsoid estimate gets ICC 0.55 and over-estimates by about 31 mL.
- **Model comparison:** an unsupervised GGMM baseline and a 2D U-Net were tried first. The 3D SegResNet was chosen because it sees the whole volume and gives smoother surfaces.

### Real-patient data and the domain gap

97 unique real studies (raw DICOM, de-identified, used with consent) were inventoried: 12 have all four sequences, 82 lack a contrast scan and 3 have only FLAIR and T2. Most have 5 mm slices, against 1 mm in BraTS. The model was trained only on BraTS and **over-predicts on these studies**, so real-patient output is research-only. Fine-tuning on corrected real cases is future work.

## Repository layout

```
brats_recon.py        Backwards-compatible entry point re-exporting the recon package
recon/                Pipeline code
  io.py, infer.py       loading, preprocessing, SegResNet inference
  postprocess.py        thresholds + size filter
  anatomy.py            SynthSeg / MNI atlas anatomy
  tracts.py             JHU atlas tracts warped to the patient
  vessels.py            hysteresis vessel segmentation from MRA / venography
  mesh.py, scene.py     marching cubes, smoothing, scene.glb + manifest.json
  slices.py             oriented slice images with tumour contours
  ingest_real.py, qc_real.py, dicom_upload.py   real-patient DICOM ingest and quality gates
  evaluate.py, splits.py                        metrics and data splits
scripts/              Command-line tools (see below)
web/                  Flask app (app.py) and static frontend (viewer, landing page, gallery)
configs/              Post-processing thresholds and size filters (YAML)
splits/               Train / validation / held-out case lists
atlases/              MNI152 template and JHU tract atlas (see docs/ATLAS_SETUP.md)
docs/                 Setup notes
reports/              QA sheets, metric tables, inventories (de-identified)
outputs/              Built scenes (scene.glb, manifest.json, previews)
tests/                pytest suite
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a GPU, install the matching `torch` build from [pytorch.org](https://pytorch.org) before the line above.

External tools used by the real-patient / DICOM path:

- [`dcm2niix`](https://github.com/rordenlab/dcm2niix) on your `PATH` (DICOM → NIfTI)
- [`HD-BET`](https://github.com/MIC-DKFZ/HD-BET) (skull stripping): `pip install hd-bet`

### Files that are not in the repository

| File | Where to put it | Notes |
| --- | --- | --- |
| Model weights | `checkpoints/brats_scale_full/best_model.pt` | Gitignored (`*.pt`). Final model "v3", trained by Abhinav. Or set `BRATS_CHECKPOINT` / pass `--checkpoint`. |
| Atlases | `atlases/MNI152_T1_1mm.nii.gz`, `atlases/jhu/JHU-ICBM-tracts-prob-2mm.nii.gz` | Copy from a local FSL install. Full details in [`docs/ATLAS_SETUP.md`](docs/ATLAS_SETUP.md). |
| BraTS 2020 data | Anywhere; pass the case folder | Download from the BraTS challenge. Not redistributed here. |

## Usage

### Run the web app

```bash
python web/app.py                    # http://localhost:8000
# PowerShell:  $env:PORT = "8001"; python web/app.py
# bash:        PORT=8001 python web/app.py
```

Open the gallery to browse built cases, or use the upload page. Drop a **folder of raw `.dcm` files** (the app finds the FLAIR, T1, T1c and T2 series, aligns and skull-strips them) or NIfTI files for the four sequences. Large folders are accepted (up to 2 GB per upload). The build runs in the background and shows progress.

A DICOM study must contain all four sequences. If one is missing the app says which and stops, instead of guessing.

### Reconstruct one BraTS case

```bash
python scripts/reconstruct.py --case path/to/BraTS20_Training_002 --model abhinav_v3
python scripts/reconstruct.py --case path/to/case --tracts        # also mesh atlas tracts
python scripts/reconstruct.py --case path/to/case --fast          # ~3x faster, fewer TTA views
```

Writes `scene.glb`, a NIfTI segmentation and `manifest.json` under `outputs/<case>/`.

### Rebuild all cases

```bash
python scripts/build_all.py --model abhinav_v3
```

### Real hospital studies (DICOM)

```bash
python scripts/inventory_real.py --root "path/to/MRI DATA"     # one CSV row per unique study, IDs hashed
python scripts/preprocess_real.py --tier FULL                  # convert, register, skull-strip
python scripts/infer_real.py --tier FULL --fast --vessels      # QC gates + inference + scene
```

Tiers: `FULL` (all four sequences), `NO_CONTRAST`, `FLAIR_T2_ONLY`.

### Tune post-processing and produce QA sheets

```bash
python scripts/cache_probs.py --model abhinav_v3               # cache held-out probability maps
python scripts/tune_postprocess.py                             # search thresholds / size filters
python scripts/qa_report.py --model abhinav_v3                 # reports/qa_abhinav_v3/index.html
```

Some scripts have default data paths pointing at the authors' Windows machines. Pass `--data-dir` / `--root` to override.

### Tests

```bash
pytest
```

## Privacy

Real patient studies are de-identified: folder names, patient IDs and study UIDs are hashed before they reach any CSV or output folder. Raw DICOM files and NIfTI volumes of real patients are not tracked in git (see `.gitignore`).

## Limitations

- Atlas-estimated anatomy and tracts are approximations, not measurements on the individual scan.
- The model was trained on BraTS only and over-predicts on real hospital scans (thick slices, mixed protocols, missing sequences).
- Vessel meshes and real-patient tumour outlines have not been reviewed by a radiologist.
- Post-processing trades a little recall for far fewer false lesions.

## Future work

Radiologist review and fine-tuning on corrected real cases; tract-proximity risk scoring; a pinned environment and Docker image.

## Acknowledgements and references

- **Data:** BraTS 2020 — Menze et al., IEEE TMI 2015; Bakas et al., Scientific Data 2017.
- **Model:** SegResNet — Myronenko, *3D MRI brain tumor segmentation using autoencoder regularization*, 2018, via [MONAI](https://monai.io) and PyTorch.
- **Tools:** [ANTs](https://github.com/ANTsX/ANTsPy), [HD-BET](https://github.com/MIC-DKFZ/HD-BET), [dcm2niix](https://github.com/rordenlab/dcm2niix), SynthSeg (via DIPY), MNI152 and JHU ICBM atlases, trimesh, three.js, Flask.

## License

No license has been chosen yet. Until one is added, all rights are reserved by the authors.
