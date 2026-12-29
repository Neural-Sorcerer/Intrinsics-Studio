# Intrinsics Studio

Camera intrinsics calibration with a **ChArUco** board, for pinhole and fisheye lenses.

- `run.py` (CLI): the full pipeline, from collecting images to checking the result
- `tool.py` (GUI): live view and image collection only; calibrate with the CLI afterwards

## Install

```bash
conda create -n intrinsics-studio python=3.12
conda activate intrinsics-studio
pip install -e ".[all]"     # CLI only: pip install -e .
```

## Calibrate a camera

Run everything from the repo root.

### 1. Create a config for the camera

Copy an existing one, e.g. `configs/DMS-I07116530.yaml`, to `configs/<camera>.yaml` and set:

- `camera`: `index` (/dev/videoN), `resolution`, `session_name` (use the camera name)
- `board`: number of squares and the measured `square_length` in mm. It must match the printed board.
- lens model:

| Lens                | `fisheye` | `wide_fov` |
| ------------------- | --------- | ---------- |
| Normal              | `false`   | `false`    |
| Fisheye up to ~160° | `true`    | `false`    |
| Fisheye above ~160° | `true`    | `true`     |

### **2. Collect images**

```bash
python run.py --config <camera> calibrate collect
```

Move the board slowly over the whole image, including edges and corners, with different tilts and distances.
Good views are saved automatically. Press `q` when the panel reports ready.
Images go to `outputs/calibration_images/session_<time>_<session_name>/`.

### **3. Calibrate** the newest session of this camera

```bash
python run.py --config <camera> calibrate calibrate
```

This writes `calibration.xml` (the intrinsics) and `calibration_corners.json` (the detected corners) to `<session>/calib/`.
The log ends with the reprojection error in pixels; lower is better.

### **4. Check the result** on the live camera

```bash
python run.py --config <camera> detect
```

Good calibration: only green dots (detected corners) are visible. Red dots (reprojected corners) showing from under them mean an error.
To check on saved images, add `--index <session folder>`. Press `f` to pause, then any key for the next image.

## Other commands

| Command                            | What it does                                                                            |
| ---------------------------------- | --------------------------------------------------------------------------------------- |
| `python run.py calibrate generate` | Create a board image                                                                    |
| `python run.py calibrate filter`   | Copy a small, diverse subset of a session to a new folder in `outputs/filtered_images/` |
| `python run.py visualize`          | Step through the corners used for calibration                                           |
| `python tool.py`                   | Open the GUI                                                                            |

Window keys: `q` quit · `s` save (`detect` needs `--save`) · `f` pause (`detect`) · `h` heatmap, `m` report (`collect`)

## Config rules

- `configs/config.yaml` holds the defaults and is used alone when `--config` is not given.
- `--config <camera>` applies `configs/<camera>.yaml` on top, so that file lists only what differs.
- CLI flags override both. `--no-<flag>` turns off a switch.
- Board lengths are entered in mm. Result files (`metadata.json`, `calibration.xml`, `calibration_corners.json`) store meters.
- `--session` picks other images: a session folder, or a `session_name` to take its newest session.
- `calibrate` and `filter` use the board recorded with the session, not the one in the config.
  To correct it, put board flags before the mode: `python run.py calibrate --square-length 100 calibrate`
- List all flags with `python run.py detect -h` or `python run.py calibrate collect -h`.
- The GUI has its own settings (**File** menu) and does not read `configs/`. Calibrate its images with `--session <folder>`.

## Code layout

```text
run.py                CLI entry point
configs/              CLI parameters: defaults + one file per camera
tool.py               GUI entry point
tool/cli/             CLI commands
tool/gui/             GUI (PySide6)
tool/engine/          shared detection, calibration and view-quality code
outputs/              results (gitignored)
```
