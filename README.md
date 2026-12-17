# 3D Brain Tumour Reconstruction & Risk Analysis

From a raw brain MRI to an interactive 3D scene: the tumour is segmented, placed among brain structures and blood vessels, measured, and shown in a browser.

Final-year capstone, Vellore Institute of Technology (Andhra Pradesh), Amaravati. Guide: Dr. Pichhika Hari Chandana.

**Team:** Sravani Dasari · Sai Venkat Abhinav Gadde · Kuruva Gayathri · Poola Shaik Shagufta Raihaan

> [!WARNING]
> **Research prototype. Not a medical device and not clinically validated.** Do not use it for diagnosis or treatment decisions. Outputs on real patient scans have not been reviewed by a radiologist.

<p align="center">
  <img src="docs/ui_checks/viewer_restyle/brats004_1440x900.png" alt="CerebraVision viewer: MRI slices with tumour outlines on the left, a glass brain with the tumour in 3D in the middle, and the tumour location list on the right" width="900">
  <br>
  <em>The web viewer for BraTS case 004: the four MRI sequences with tumour outlines (left), the 3D brain and tumour (centre), and the structures the tumour touches (right).</em>
</p>

---

## Contents

1. [The project in one minute](#the-project-in-one-minute)
2. [Key terms](#key-terms)
3. [How it works (big picture)](#how-it-works-big-picture)
4. [What it does, stage by stage](#what-it-does)
5. [Inside each stage](#inside-each-stage)
6. [Results](#results)
7. [Repository layout](#repository-layout)
8. [Setup](#setup)
9. [Usage](#usage)
10. [Web app and API](#web-app-and-api)
11. [Privacy](#privacy)
12. [Limitations](#limitations)
13. [Future work](#future-work)
14. [Acknowledgements and references](#acknowledgements-and-references)
15. [License](#license)

---

## The project in one minute

A brain MRI is a stack of hundreds of grey 2D pictures. A radiologist scrolls through them and builds a 3D picture in their head. This project does that step on a computer:

1. **Find the tumour.** A 3D neural network marks every voxel (a tiny 1 mm cube of the scan) that belongs to the tumour, and splits the tumour into its parts.
2. **Find what is around it.** Brain regions (lobes, deep nuclei), white-matter tracts and blood vessels are located in the same scan.
3. **Measure it.** Tumour volume is counted voxel by voxel and compared with the quick ABC/2 estimate used in clinics.
4. **Show it.** Everything becomes a 3D model that opens in a web browser, where you can rotate it, hide layers and scroll through slices.

```mermaid
flowchart LR
    A["🧠 MRI scan<br/>(4 sequences)"] --> B["🤖 AI finds<br/>the tumour"]
    B --> C["🗺️ Add brain<br/>structures"]
    C --> D["📏 Measure<br/>volume"]
    D --> E["🖥️ 3D view<br/>in the browser"]
```

---

## Key terms

| Term | Plain meaning |
| --- | --- |
| **MRI sequence** | One type of MRI picture. Each shows tissue differently. This project uses four: **FLAIR** (swelling shows bright), **T1** (normal anatomy), **T1c / T1ce** (T1 after contrast dye; active tumour lights up) and **T2** (fluid shows bright). |
| **DICOM** | The file format scanners produce: one file per 2D slice, plus patient and scanner details. |
| **NIfTI** (`.nii.gz`) | A research format that stores a whole 3D volume in one file. |
| **Voxel** | A 3D pixel. Here, after resampling, one voxel = 1 mm × 1 mm × 1 mm = 1 mm³. |
| **Segmentation** | Labelling every voxel as "tumour part X" or "not tumour". |
| **WT / TC / ET** | The three nested tumour regions used by BraTS. See the diagram below. |
| **BraTS** | Brain Tumor Segmentation challenge. Public MRI cases with expert tumour labels. This project uses BraTS 2020. |
| **SegResNet** | The 3D neural network used here (from the MONAI library). |
| **Dice score** | Overlap between the AI's mask and the expert's mask. 0 = no overlap, 1 = perfect. |
| **HD95** | How far apart the two outlines are, in mm (95th percentile). Lower is better. |
| **ICC** | Agreement between two sets of measurements. 1 = perfect agreement. |
| **ABC/2** | A quick bedside estimate of volume: measure the three longest diameters A, B, C and compute A × B × C / 2. |
| **Mesh / `.glb`** | A 3D surface made of triangles. `.glb` is the standard file format for web 3D. |
| **Atlas** | A reference "average brain" with regions already labelled, which can be warped onto a patient's scan. |

**How the tumour regions nest:**

```mermaid
flowchart TB
    subgraph WT["Whole tumour (WT) = everything abnormal"]
        direction TB
        ED["Edema (ED)<br/>swelling around the tumour<br/>🟡 yellow in the viewer"]
        subgraph TC["Tumour core (TC) = the solid tumour"]
            direction LR
            NCR["Necrosis (NCR)<br/>dead tissue in the centre<br/>🔴 red"]
            ET["Enhancing tumour (ET)<br/>active rim, lights up with contrast<br/>🔵 blue"]
        end
    end
```

ET sits inside TC, and TC sits inside WT. The pipeline enforces this rule (ET ⊂ TC ⊂ WT) after the network runs.

---

## How it works (big picture)

```mermaid
flowchart TB
    subgraph IN["1 · Input"]
        I1["FLAIR"]
        I2["T1"]
        I3["T1c"]
        I4["T2"]
        I5["MRA / venography<br/>(optional, for vessels)"]
    end

    subgraph PREP["2 · Prepare"]
        P1["Find series and convert<br/>DICOM → NIfTI (dcm2niix)"]
        P2["Resample to 1 mm<br/>N4 bias correction"]
        P3["Rigid registration (ANTs)<br/>to the thinnest 3D T1"]
        P4["Skull stripping (HD-BET)<br/>z-score normalisation"]
        P1 --> P2 --> P3 --> P4
    end

    subgraph AI["3 · Tumour AI"]
        S1["3D SegResNet (MONAI)<br/>sliding window + flip TTA"]
        S2["Probability maps<br/>ET · TC · WT"]
        S1 --> S2
    end

    subgraph CLEAN["4 · Clean-up"]
        C1["Thresholds + minimum<br/>component size"]
    end

    subgraph CTX["5 · Context"]
        X1["Lobes, cortex, deep nuclei<br/>(SynthSeg or MNI atlas)"]
        X2["White-matter tracts<br/>(JHU atlas)"]
        X3["Vessels<br/>(from MRA / venography)"]
    end

    subgraph SCENE["6 · 3D scene"]
        M1["Marching cubes +<br/>Taubin smoothing"]
        M2["Volume: voxel count<br/>vs ABC/2"]
        M3["scene.glb +<br/>manifest.json"]
        M1 --> M3
        M2 --> M3
    end

    subgraph WEB["7 · Web atlas"]
        W1["Flask server"]
        W2["three.js viewer<br/>in the browser"]
        W1 --> W2
    end

    IN --> PREP --> AI --> CLEAN --> CTX --> SCENE --> WEB
```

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

---

## Inside each stage

### Preparing the scan

Scans from different machines differ in brightness, angle and slice thickness. Preparation puts every study into the same shape before the AI sees it.

```mermaid
flowchart LR
    A["Raw DICOM folder"] --> B["Group slices into<br/>series by header"]
    B --> C{"Which sequence<br/>is each series?"}
    C --> D["dcm2niix<br/>→ NIfTI"]
    D --> E["Resample<br/>to 1 mm"]
    E --> F["N4: remove<br/>brightness drift"]
    F --> G["ANTs: align all four<br/>to the thinnest 3D T1"]
    G --> H["HD-BET: remove<br/>skull and scalp"]
    H --> I["z-score: same<br/>brightness scale"]
    I --> J["Ready for<br/>the model"]
```

| Step | Why it is needed |
| --- | --- |
| Resample to 1 mm | The model was trained on 1 mm voxels; every scan must match. |
| N4 bias correction | MRI coils make one side of the image brighter. N4 flattens this. |
| Rigid registration | The four sequences are taken minutes apart and the head moves. Registration lines them up voxel for voxel. |
| Skull stripping | Bone and scalp can look like tumour. HD-BET removes everything outside the brain. |
| z-score normalisation | Scanner brightness has no fixed unit. Each sequence is rescaled to mean 0, standard deviation 1 inside the brain. |

### The tumour model (SegResNet)

SegResNet is a 3D encoder–decoder network. The encoder shrinks the scan step by step to learn *what* is in it; the decoder grows it back to full size to say *where*. Skip connections carry fine detail across.

```mermaid
flowchart TB
    IN["Input: 4 sequences<br/>4 × 96 × 96 × 96 patch"]

    subgraph ENC["Encoder (learns what)"]
        E1["InitConv + ResBlock ×1<br/>16 channels · 96³"]
        E2["Down + ResBlock ×2<br/>32 channels · 48³"]
        E3["Down + ResBlock ×2<br/>64 channels · 24³"]
        E4["Down + ResBlock ×4<br/>128 channels · 12³"]
        E1 --> E2 --> E3 --> E4
    end

    subgraph DEC["Decoder (learns where)"]
        D3["Up + ResBlock ×1<br/>64 channels · 24³"]
        D2["Up + ResBlock ×1<br/>32 channels · 48³"]
        D1["Up + ResBlock ×1<br/>16 channels · 96³"]
        D3 --> D2 --> D1
    end

    OUT["Output: 3 probability maps<br/>ET · TC · WT (sigmoid)"]

    IN --> E1
    E4 --> D3
    E3 -. skip .-> D3
    E2 -. skip .-> D2
    E1 -. skip .-> D1
    D1 --> OUT
```

| Setting | Value |
| --- | --- |
| Library | MONAI `SegResNet` (PyTorch) |
| Input / output channels | 4 sequences in, 3 regions out (ET, TC, WT) |
| Initial filters | 16 (doubles at each down step: 16 → 32 → 64 → 128) |
| Residual blocks | encoder (1, 2, 2, 4), decoder (1, 1, 1) |
| Dropout | 0.2 |
| Patch size | 96 × 96 × 96 voxels at 1 mm |
| Inference | Gaussian-weighted sliding window, overlap 0.625, with flipped copies averaged (test-time augmentation). `--fast` uses fewer flips. |
| Final model | "v3" (`abhinav_v3`), trained by Abhinav |

A ResBlock is: group normalisation → ReLU → 3×3×3 convolution, twice, with the input added back to the output. Adding the input back lets very deep networks train stably.

Each output uses its own sigmoid (not one softmax), because a voxel can belong to several nested regions at once: an enhancing voxel is also in the core and in the whole tumour.

### Cleaning up the prediction

The raw network output has small false blobs, often in vessels or bright spots far from the tumour. Clean-up removes them.

```mermaid
flowchart LR
    A["Probability maps<br/>ET, TC, WT"] --> B["Keep voxels<br/>inside the brain mask"]
    B --> C["Threshold each map<br/>(0.7)"]
    C --> D["Enforce nesting<br/>ET ⊂ TC ⊂ WT"]
    D --> E["Drop blobs smaller than<br/>the minimum size"]
    E --> F{"Total ET<br/>< 100 voxels?"}
    F -- yes --> G["Relabel ET<br/>as necrosis"]
    F -- no --> H["Keep ET"]
    G --> I["Final labels:<br/>NCR · ED · ET"]
    H --> I
```

Values in [`configs/postprocess_abhinav_v3.yaml`](configs/postprocess_abhinav_v3.yaml) (chosen by `scripts/tune_postprocess.py`):

| Parameter | ET | TC | WT |
| --- | --- | --- | --- |
| Probability threshold | 0.7 | 0.7 | 0.7 |
| Minimum blob size (voxels = mm³) | 100 | 300 | 600 |
| Minimum total ET (voxels) | 100 | — | — |

Blobs are counted with 26-connectivity (voxels touching by a face, an edge or a corner count as connected). The brain mask is closed with 2 iterations before holes are filled.

### Adding anatomical context

```mermaid
flowchart TB
    T["Patient T1 scan"] --> Q{"SynthSeg<br/>available and<br/>working?"}
    Q -- yes --> S["SynthSeg on the<br/>patient's own scan<br/>(cortex, deep nuclei,<br/>ventricles, cerebellum)"]
    Q -- no --> M["MNI atlas<br/>warped to the patient"]
    T --> L["Lobes: MNI atlas<br/>warped with ANTs"]
    T --> J["Tracts: JHU atlas<br/>warped with ANTs<br/>(optional, --tracts)"]
    V["MRA / venography<br/>(optional)"] --> VS["Hysteresis<br/>vessel segmentation"]
    S --> R["Structures near the tumour<br/>(overlap or distance in mm)"]
    M --> R
    L --> R
    J --> R
    VS --> R
    R --> MF["Recorded in manifest.json<br/>with the method used"]
```

The viewer shows, for each structure, whether the tumour **overlaps** it or how many **mm** away it is (listed when within 10 mm). Tracts available from the JHU atlas: corticospinal tract, inferior fronto-occipital fasciculus, arcuate / superior longitudinal fasciculus and uncinate fasciculus, left and right. See [`docs/ATLAS_SETUP.md`](docs/ATLAS_SETUP.md).

### Building the 3D scene

```mermaid
flowchart LR
    L["Label volume<br/>(1 mm voxels)"] --> MC["Marching cubes:<br/>voxels → triangles"]
    MC --> TS["Taubin smoothing:<br/>remove staircase look<br/>without shrinking"]
    TS --> G["One .glb per structure<br/>+ combined scene.glb"]
    L --> V1["Voxel count<br/>→ volume in cm³"]
    L --> V2["ABC/2 estimate"]
    V1 --> MF["manifest.json<br/>(volumes, colours,<br/>proximity, method)"]
    V2 --> MF
    G --> OUT["outputs/&lt;case&gt;/"]
    MF --> OUT
```

Each case folder in `outputs/` contains:

| File | What it is |
| --- | --- |
| `scene.glb` (+ `scene.glb.gz`) | The whole 3D scene in one file (gzip copy for faster loading) |
| `edema.glb`, `necrosis.glb`, `enhancing.glb`, `brain.glb`, … | One mesh per structure |
| `manifest.json` | Volumes, colours, which method made each structure, tumour location and distances |
| `pred_seg.nii.gz`, `anatomy_seg.nii.gz` | The segmentations as NIfTI volumes |
| `preview.png` | A still render of the scene |
| `slices/` | Slice images with tumour outlines |

<p align="center">
  <img src="outputs/BraTS20_Training_002/preview.png" alt="Rendered glass brain with the tumour inside: yellow edema around blue enhancing tumour" width="640">
  <br>
  <em><code>preview.png</code> for BraTS case 002: the glass brain with edema (yellow), necrosis (red) and enhancing tumour (blue).</em>
</p>

---

## Results

All figures below are on 60 held-out BraTS 2020 cases (split: 289 train / 20 validation / 60 test, seed 42).

```mermaid
pie showData title BraTS 2020 cases used (369 total)
    "Training" : 289
    "Validation" : 20
    "Held-out test" : 60
```

| Metric | WT | TC | ET |
| --- | --- | --- | --- |
| Dice | 0.871 | 0.716 | 0.633 |
| HD95 (mm) | 8.97 | 13.45 | 14.02 |

**How to read this:** whole-tumour overlap with the experts is high (0.87 of 1). The smaller inner regions are harder: the enhancing rim is thin, so a 1–2 voxel shift costs a lot of Dice.

- **Post-processing:** false lesions 863 → 97 (−89%); mean Dice 0.765 → 0.777; precision 0.735 → 0.787; HD95 14.7 → 11.6 mm. Recall falls from 0.857 to 0.811. Small real lesions are sometimes removed along with the noise.
- **Volume:** voxel-count volume agrees with ground truth at ICC 0.93 (bias −2.6 mL, median error 5.85 mL). The ABC/2 ellipsoid estimate gets ICC 0.55 and over-estimates by about 31 mL.
- **Model comparison:** an unsupervised GGMM baseline and a 2D U-Net were tried first. The 3D SegResNet was chosen because it sees the whole volume and gives smoother surfaces.

**Effect of post-processing at a glance:**

| | Before | After | Change |
| --- | --- | --- | --- |
| False lesions | 863 | 97 | −89% |
| Mean Dice | 0.765 | 0.777 | ↑ |
| Precision | 0.735 | 0.787 | ↑ |
| HD95 (mm) | 14.7 | 11.6 | ↓ (better) |
| Recall | 0.857 | 0.811 | ↓ (trade-off) |

**Volume: voxel count vs ABC/2:**

| Method | ICC with ground truth | Typical error |
| --- | --- | --- |
| Voxel count (this project) | **0.93** | bias −2.6 mL, median error 5.85 mL |
| ABC/2 (bedside estimate) | 0.55 | over-estimates by ~31 mL |

ABC/2 assumes the tumour is an ellipsoid. Real tumours are irregular, so counting voxels is far more accurate.

<p align="center">
  <img src="reports/qa_abhinav_v3/images/BraTS20_Training_002/axial.png" alt="Axial FLAIR slice with a green expert outline and a red AI outline around the tumour, closely matching" width="320">
  <br>
  <em>QA sheet example (case 002): green = expert outline, red = model outline. The full QA sheet is <code>reports/qa_abhinav_v3/index.html</code>.</em>
</p>

### Real-patient data and the domain gap

97 unique real studies (raw DICOM, de-identified, used with consent) were inventoried: 12 have all four sequences, 82 lack a contrast scan and 3 have only FLAIR and T2. Most have 5 mm slices, against 1 mm in BraTS. The model was trained only on BraTS and **over-predicts on these studies**, so real-patient output is research-only. Fine-tuning on corrected real cases is future work.

```mermaid
pie showData title Real studies by available sequences (97 total)
    "FULL: all four" : 12
    "NO_CONTRAST: T1c missing" : 82
    "FLAIR_T2_ONLY" : 3
```

**Why the model struggles on these scans (the "domain gap"):**

| | BraTS (training data) | Real hospital studies |
| --- | --- | --- |
| Slice thickness | 1 mm | mostly 5 mm |
| Sequences | always all four | 12 of 97 have all four |
| Preparation | already aligned and skull-stripped | raw DICOM, mixed protocols |
| Expert labels | yes | no |

---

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
  labels.py             names, colours and groups of every structure
  progress.py, timing.py                        build-progress tracking for the web app
  review_real.py        review sheets for real-patient output
scripts/              Command-line tools (see below)
web/                  Flask app (app.py) and static frontend (viewer, landing page, gallery)
configs/              Post-processing thresholds and size filters (YAML)
splits/               Train / validation / held-out case lists
atlases/              MNI152 template and JHU tract atlas (see docs/ATLAS_SETUP.md)
docs/                 Setup notes
reports/              QA sheets, metric tables, inventories (de-identified)
outputs/              Built scenes (scene.glb, manifest.json, previews)
data/cases/           Three sample BraTS cases (002, 004, 022)
tests/                pytest suite
```

**Which module does which stage:**

```mermaid
flowchart LR
    subgraph recon["recon/ package"]
        io["io.py<br/>load + prepare"] --> infer["infer.py<br/>SegResNet"]
        infer --> pp["postprocess.py<br/>clean-up"]
        pp --> anat["anatomy.py<br/>tracts.py<br/>vessels.py"]
        anat --> mesh["mesh.py<br/>scene.py<br/>slices.py"]
        ing["ingest_real.py<br/>qc_real.py<br/>dicom_upload.py"] --> io
        ev["evaluate.py<br/>splits.py"]
    end
    cli["scripts/*.py<br/>command line"] --> recon
    app["web/app.py<br/>Flask"] --> recon
    mesh --> out[("outputs/&lt;case&gt;/")]
    out --> app
    pp -.-> ev
```

---

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a GPU, install the matching `torch` build from [pytorch.org](https://pytorch.org) before the line above. CPU works; NVIDIA GPUs (CUDA) and Apple Silicon (MPS) are faster.

External tools used by the real-patient / DICOM path:

- [`dcm2niix`](https://github.com/rordenlab/dcm2niix) on your `PATH` (DICOM → NIfTI)
- [`HD-BET`](https://github.com/MIC-DKFZ/HD-BET) (skull stripping): `pip install hd-bet`

### Files that are not in the repository

| File | Where to put it | Notes |
| --- | --- | --- |
| Model weights | `checkpoints/brats_scale_full/best_model.pt` | Gitignored (`*.pt`). Final model "v3", trained by Abhinav. Or set `BRATS_CHECKPOINT` / pass `--checkpoint`. |
| Atlases | `atlases/MNI152_T1_1mm.nii.gz`, `atlases/jhu/JHU-ICBM-tracts-prob-2mm.nii.gz` | Copy from a local FSL install. Full details in [`docs/ATLAS_SETUP.md`](docs/ATLAS_SETUP.md). |
| BraTS 2020 data | Anywhere; pass the case folder | Download from the BraTS challenge. Not redistributed here. |

### Setup checklist

```mermaid
flowchart TB
    A["Install Python 3.10+"] --> B["Create venv and<br/>pip install -r requirements.txt"]
    B --> C["Put best_model.pt in<br/>checkpoints/brats_scale_full/"]
    C --> D{"Using real DICOM<br/>studies?"}
    D -- yes --> E["Install dcm2niix and HD-BET"]
    D -- no --> F{"Want tract meshes?"}
    E --> F
    F -- yes --> G["Copy atlases from FSL<br/>(docs/ATLAS_SETUP.md)"]
    F -- no --> H["Ready ✅"]
    G --> H
```

---

## Usage

**Which command do I need?**

```mermaid
flowchart TB
    Q{"What do you<br/>want to do?"}
    Q -- "Explore cases in a browser /<br/>upload a scan" --> A["python web/app.py"]
    Q -- "Build one BraTS case" --> B["scripts/reconstruct.py"]
    Q -- "Rebuild every case" --> C["scripts/build_all.py"]
    Q -- "Process real hospital DICOM" --> D["inventory_real.py →<br/>preprocess_real.py →<br/>infer_real.py"]
    Q -- "Tune clean-up / make QA sheets" --> E["cache_probs.py →<br/>tune_postprocess.py →<br/>qa_report.py"]
    Q -- "Check the code" --> F["pytest"]
```

### Run the web app

```bash
python web/app.py                    # http://localhost:8000
# PowerShell:  $env:PORT = "8001"; python web/app.py
# bash:        PORT=8001 python web/app.py
```

Open the gallery to browse built cases, or use the upload page. Drop a **folder of raw `.dcm` files** (the app finds the FLAIR, T1, T1c and T2 series, aligns and skull-strips them) or NIfTI files for the four sequences. Large folders are accepted (up to 2 GB per upload). The build runs in the background and shows progress.

A DICOM study must contain all four sequences. If one is missing the app says which and stops, instead of guessing.

<p align="center">
  <img src="docs/ui_checks/viewer_restyle/upload_1440x900.png" alt="Upload page titled Open a scan, with a drag-and-drop area and a Build 3D model button" width="640">
  <br>
  <em>The upload page: drag in a scan folder and press <b>Build 3D model</b>.</em>
</p>

### Reconstruct one BraTS case

```bash
python scripts/reconstruct.py --case path/to/BraTS20_Training_002 --model abhinav_v3
python scripts/reconstruct.py --case path/to/case --tracts        # also mesh atlas tracts
python scripts/reconstruct.py --case path/to/case --fast          # ~3x faster, fewer TTA views
```

Writes `scene.glb`, a NIfTI segmentation and `manifest.json` under `outputs/<case>/`.

Three sample cases are included in `data/cases/` (BraTS20_Training_002, 004 and 022), so you can try this without downloading BraTS:

```bash
python scripts/reconstruct.py --case data/cases/BraTS20_Training_002 --model abhinav_v3
```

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

```mermaid
flowchart LR
    R["Folder of hospital<br/>DICOM studies"] --> INV["inventory_real.py<br/>one CSV row per study<br/>IDs hashed"]
    INV --> T{"Which sequences<br/>are present?"}
    T -- "all four" --> F["FULL"]
    T -- "no T1c" --> N["NO_CONTRAST"]
    T -- "FLAIR + T2 only" --> O["FLAIR_T2_ONLY"]
    F --> PRE["preprocess_real.py<br/>convert · register ·<br/>skull-strip"]
    N --> PRE
    O --> PRE
    PRE --> QC{"QC gates<br/>pass?"}
    QC -- yes --> INF["infer_real.py<br/>inference + scene"]
    QC -- no --> STOP["Blocked, with<br/>the reason logged"]
    INF --> OUT[("outputs/ +<br/>reports/")]
```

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

---

## Web app and API

```mermaid
sequenceDiagram
    actor U as User
    participant B as Browser (three.js viewer)
    participant F as Flask (web/app.py)
    participant P as Pipeline (recon/)
    participant D as outputs/

    U->>B: Drop scan folder, press "Build 3D model"
    B->>F: POST /api/cases (files)
    F->>P: Start build in background
    F-->>B: case_id
    loop every few seconds
        B->>F: GET /api/cases/{id}/job
        F-->>B: current stage + times
    end
    P->>D: scene.glb, manifest.json, slices
    B->>F: GET /api/cases/{id}/scene.glb + manifest.json
    F->>D: read files
    F-->>B: 3D scene + metadata
    B-->>U: Interactive 3D brain
```

**Build stages shown in the progress bar:**

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Loading
    Loading --> Tumor: scans read and prepared
    Tumor --> Anatomy: tumour segmented
    Anatomy --> Lobes: structures found
    Lobes --> Meshing: lobes labelled
    Meshing --> Done: scene.glb written
    Done --> [*]
    Loading --> Error
    Tumor --> Error
    Anatomy --> Error
    Meshing --> Error
```

**Pages and endpoints:**

| Route | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Landing page and case gallery |
| `/how-it-works` | GET | Plain-language explanation page |
| `/credits` | GET | Credits and references |
| `/viewer?case=<id>` | GET | 3D viewer for one case |
| `/api/catalog` | GET | Catalog of available cases |
| `/api/identify` | POST | Identify which file is which sequence before upload |
| `/api/cases` | GET | List built cases |
| `/api/cases` | POST | Upload a DICOM folder or NIfTI files and start a build |
| `/api/cases/<id>/job` | GET | Build progress (stage, times, errors) |
| `/api/cases/<id>/manifest.json` | GET | Volumes, colours, structures, proximity |
| `/api/cases/<id>/scene.glb` | GET | The 3D scene |
| `/api/cases/<id>/preview.png` | GET | Still render |
| `/api/cases/<id>/volume` | GET | Volume data for the slice views |
| `/api/cases/<id>/slice` | GET | One MRI slice image |
| `/api/cases/<id>/overlay` | GET | One slice with tumour outlines |

**What you can do in the viewer:** rotate and zoom the brain; switch view presets (glass + tumour, tumour focus, anatomy, tumour + tracts, vessels); hide or show any structure; scroll axial, coronal and sagittal slices of all four sequences with tumour outlines; adjust window / level and opacity; search structures; read the tumour-location list; take a guided tour; save a PNG.

---

## Privacy

Real patient studies are de-identified: folder names, patient IDs and study UIDs are hashed before they reach any CSV or output folder. Raw DICOM files and NIfTI volumes of real patients are not tracked in git (see `.gitignore`).

```mermaid
flowchart LR
    A["Hospital DICOM<br/>(names, IDs, UIDs)"] --> B["Hash folder names,<br/>patient IDs, study UIDs"]
    B --> C["study_xxxxxxxxxxxx<br/>(no personal details)"]
    C --> D["CSV reports and<br/>outputs/ folders"]
    A -. "never committed<br/>(.gitignore)" .-x G["git repository"]
```

---

## Limitations

- Atlas-estimated anatomy and tracts are approximations, not measurements on the individual scan.
- The model was trained on BraTS only and over-predicts on real hospital scans (thick slices, mixed protocols, missing sequences).
- Vessel meshes and real-patient tumour outlines have not been reviewed by a radiologist.
- Post-processing trades a little recall for far fewer false lesions.

## Future work

Radiologist review and fine-tuning on corrected real cases; tract-proximity risk scoring; a pinned environment and Docker image.

---

## Acknowledgements and references

- **Data:** BraTS 2020 — Menze et al., IEEE TMI 2015; Bakas et al., Scientific Data 2017.
- **Model:** SegResNet — Myronenko, *3D MRI brain tumor segmentation using autoencoder regularization*, 2018, via [MONAI](https://monai.io) and PyTorch.
- **Tools:** [ANTs](https://github.com/ANTsX/ANTsPy), [HD-BET](https://github.com/MIC-DKFZ/HD-BET), [dcm2niix](https://github.com/rordenlab/dcm2niix), SynthSeg (via DIPY), MNI152 and JHU ICBM atlases, trimesh, three.js, Flask.

## License

No license has been chosen yet. Until one is added, all rights are reserved by the authors.
