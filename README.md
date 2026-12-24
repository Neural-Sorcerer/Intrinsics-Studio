# Intrinsics Studio — Detection & Camera Calibration

A toolkit for **ChArUco** board detection, camera calibration and
calibration-data collection. It ships two front-ends over the same core engine:

- **Intrinsics Studio** — a PySide6 desktop GUI (`python tool.py`)
- **CLI** — a single command-line entry point (`python run.py <tool> …`)

## Features

- **Desktop GUI (Intrinsics Studio)**: live camera view, board/geometry settings,
  data-collection controls and a real-time calibration-readiness dashboard.
- **Quality-guided collection**: keeps only sharp, diverse views (variance-of-Laplacian
  blur gate + coverage diversity), with a live coverage heatmap and a
  “ready to calibrate” readiness panel. The GUI reuses the exact same
  `DataQualityJudge` engine the CLI uses.
- **Charuco detection & visualization**: markers, corners, board pose axes and
  projected 3D grid points, on images, folders, videos or a live camera.
- **Camera calibration**: pinhole and fisheye models, with optional undistortion test.
- **Board generation**: printable ChArUco board images with configurable geometry.
- **CLI ⇄ GUI parity**: `python run.py calibrate collect --use-quality-judge`
  mirrors the GUI’s quality-guided collection.

## Install

You need [conda](https://docs.conda.io/en/latest/miniconda.html).

```bash
conda create -n intrinsics-studio python=3.12
conda activate intrinsics-studio
pip install -e ".[all]"
```

> CLI only, without the GUI packages: `pip install -e .`

## Project layout

Everything the tool needs lives under `tool/`; the repo root only holds the two
entry-point scripts and project metadata.

```
.
├── tool.py              # GUI entry point:  python tool.py
├── run.py               # CLI entry point:  python run.py <tool> …
├── config.yaml          # CLI parameters (CLI flags override them)
├── pyproject.toml       # dependencies
├── README.md
├── outputs/             # generated data (gitignored)
└── tool/                # all code & data, split by tool
    ├── gui/             # GUI tool (Intrinsics Studio)
    │   ├── app/         # app identity, paths and GUI constants
    │   ├── ui/          # PySide6 panels and the main window
    │   └── core/        # camera worker, frame processor, collectors, config model
    ├── cli/             # simple key-driven OpenCV tool
    │   └── scripts/     # CLI tools dispatched by run.py
    └── engine/          # shared engine used by both tools
        ├── src/         # detection & calibration (CharucoDetector, CameraCalibrator)
        ├── configs/     # engine config (config.py) + GUI defaults (default_config.yaml)
        ├── utils/       # data-quality judge, sample filtering, helpers
        └── assets/      # sample intrinsics + generated board images
```

The two tools are kept separate (`gui/` and `cli/`) and share only the engine in
`tool/engine/`. Each entry point adds its own tool folder plus `tool/engine/` to the
import path, so packages are imported by their short names (`from ui…`, `from core…`,
`from src…`) and the tools run from the repo root.

## GUI usage

```bash
python tool.py
```

Launches Intrinsics Studio. Pick a camera, set the board geometry, press **Start**,
and (in quality-guided mode) collect diverse sharp frames until the readiness
panel reports the set is ready. Load/save settings via the **File** menu; the
GUI starts from `tool/engine/configs/default_config.yaml`.

## CLI usage

`run.py` is a thin dispatcher; everything after the tool name is forwarded to
that tool. Use `python run.py <tool> -h` for a tool’s own options.

```bash
python run.py detect    --index 0 --resolution HD
python run.py calibrate collect   --index 0 --use-quality-judge --auto-save
python run.py calibrate calibrate --input-dir outputs/… --fisheye --undistort
python run.py visualize --json … --images …
```

### Config file — `config.yaml`

All CLI parameters can be kept in `config.yaml` at the repo root (loaded automatically;
pick another file with `--config my.yaml`). It has a shared `board:` section plus one
section per tool (`detect`, `calibrate.<mode>`, `visualize`); keys are the flag names
with `_`. **A flag typed on the CLI overrides the config**, and `--no-<flag>` turns off a
switch the config enables. Unknown keys and invalid values are rejected.

```bash
python run.py calibrate collect                                  # everything from config.yaml
python run.py calibrate collect --resolution SH3 --index 14      # override two values
python run.py calibrate calibrate --no-undistort                 # switch off a config `true`
python run.py --config configs_sh3.yaml calibrate calibrate      # another config file
```

### Detection — `python run.py detect …`

```bash
# From a camera, video, or image (index = camera index | video path | image path)
python run.py detect --index 0

# Save frames and project 3D points using known intrinsics
python run.py detect --index 0 --save --output-dir outputs
python run.py detect --index 0 --camera-params tool/engine/assets/intrinsics.xml --project-points
```

- `--index`: camera index, video file path, or image path
- `--output-dir`: output directory for saved frames
- `--save` / `--save-all`: save on `s` keypress / save every frame
- `--camera-params`: path to a camera-intrinsics `.xml`
- `--draw-charuco-markers-cv2` / `--draw-charuco-corners-cv2`: OpenCV-style marker / corner overlays with ids
- `--draw-charuco-corners`, `--draw-board-pose-cv2`, `--project-points` (project the board’s 3D grid back
  onto the image): on by default, switch off with `--no-<flag>`
- `--use-estimate-pose-charuco-board`: estimate the pose with `estimatePoseCharucoBoard`

### Calibration — `python run.py calibrate <mode> …`

Common board arguments: `--board-id`, `--x-squares`, `--y-squares`,
`--square-length` (m), `--marker-length` (m, default 75% of the square).

```bash
# 0) Generate a printable board image
python run.py calibrate generate --output-file board.png --pixels-per-square 300 --margin-percent 0.05

# 1) Collect calibration images (with quality/diversity gating).
#    Each run writes into its own timestamped `session_<timestamp>[_<name>]` subfolder
#    of --output-dir, with a `report/` subfolder next to the images holding
#    `metadata.json` (board/camera used), the coverage heatmap and the summary.
#    All paths are used exactly as given (relative to the repo root) - nothing is
#    prefixed with outputs/ implicitly.
python run.py calibrate collect --index 0 --output-dir outputs/calibration_images --session-name sh3 \
    --use-quality-judge --target-samples 50 --auto-save

# 2) (optional) Filter an existing dataset for diversity
python run.py calibrate filter --input-dir outputs/raw_images --output-dir outputs/filtered_images --target-samples 50

# 3) Calibrate (pinhole or --fisheye). Point --input-dir at one session folder;
#    bad views are pruned automatically (per-view RMS outliers are dropped and
#    the calibration is re-run).
python run.py calibrate calibrate --input-dir outputs/calibration_images/session_… --output-file outputs/calibration_images/session_…/calib/calibration.xml
python run.py calibrate calibrate --input-dir outputs/calibration_images/session_… --output-file outputs/calibration_images/session_…/calib/calibration.xml --fisheye
# Fisheye with FoV > ~160° (e.g. SH3): cv2.fisheye cannot model corners ≥ 90° off-axis;
# --wide-fov seeds K from a central pinhole fit and drops corners > 85° off-axis
python run.py calibrate calibrate --input-dir outputs/calibration_images/session_… --output-file outputs/calibration_images/session_…/calib/calibration.xml --fisheye --wide-fov

# 4) Test by undistorting (--balance 0.0 crops, 1.0 stretches)
python run.py calibrate calibrate --input-dir outputs/calibration_images/session_… --output-file outputs/calibration_images/session_…/calib/calibration.xml \
    --fisheye --undistort --balance 1.0
```

- **generate**: `--output-file`, `--pixels-per-square`, `--margin-percent`
- **collect**: `--index`, `--output-dir`, `--session-name`, `--resolution` (SS, SD, HD, FHD, UHD, OMS, SG5, SH3, DMS, SN2),
  `--min-sharpness`, `--use-quality-judge`, `--target-samples`, `--auto-save`
- **calibrate**: `--input-dir`, `--pattern`, `--output-file`, `--fisheye`, `--wide-fov`,
  `--undistort`, `--balance`, `--simple`
- **filter**: `--input-dir`, `--output-dir`, `--target-samples`

### Visualize — `python run.py visualize …`

```bash
python run.py visualize --json path/to/corners.json --images path/to/images
```

## Note on board generation

This toolkit can generate PNG board images, which are fine for digital use and
testing. For **printing**, prefer a vector format (PDF) for crisp results —
e.g. the [Calib.io Camera Calibration Pattern Generator](https://calib.io/pages/camera-calibration-pattern-generator).
