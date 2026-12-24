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

Run everything from the repo root. All parameters live in [`config.yaml`](config.yaml).

**1. Describe your setup** in `config.yaml`:
- `board`: number of squares and the measured `square_length` in meters. It must match the printed board.
- `calibrate.collect`: camera `index`, `resolution`, `session_name`

**2. Collect images**

```bash
python run.py calibrate collect
```

Move the board slowly over the whole image, including edges and corners, with different tilts and distances.
Good views are saved automatically. Press `q` when the panel reports ready.
Images go to `outputs/calibration_images/session_<time>_<name>/`.

**3. Calibrate**: choose the lens model and pass the session folder

| Lens | Flags | In `config.yaml` |
|---|---|---|
| Normal | `--no-fisheye --no-wide-fov` | `fisheye: false`, `wide_fov: false` |
| Fisheye up to ~160° | `--fisheye --no-wide-fov` | `fisheye: true`, `wide_fov: false` |
| Fisheye above ~160° | `--fisheye --wide-fov` | `fisheye: true`, `wide_fov: true` |

```bash
SESSION=outputs/calibration_images/session_XXX
python run.py calibrate calibrate --input-dir $SESSION --output-file $SESSION/calib/calibration.xml --fisheye --no-wide-fov
```

This writes `calibration.xml` (the intrinsics) and `calibration_corners.json` (the detected corners).
The log ends with the reprojection error in pixels; lower is better.

**4. Check the result**

```bash
python run.py detect --index $SESSION --camera-params $SESSION/calib/calibration.xml
```

Good calibration: only green dots (detected corners) are visible. Red dots (reprojected corners) showing from under them mean an error.
Press `f` to pause, then any key for the next image.
For a live camera, pass its number and mode: `--index 0 --resolution HD`.

## Other commands

| Command | What it does |
|---|---|
| `python run.py calibrate generate` | Create a board image |
| `python run.py calibrate filter` | Copy a small, diverse subset of a large session |
| `python run.py visualize` | Step through the corners used for calibration |
| `python tool.py` | Open the GUI |

Window keys: `q` quit · `s` save (`detect` needs `--save`) · `f` pause (`detect`) · `h` heatmap, `m` report (`collect`)

## Config rules

- A CLI flag overrides `config.yaml`. `--no-<flag>` turns off a switch.
- Board flags go before the mode: `python run.py calibrate --x-squares 9 generate`
- Use another config with `python run.py --config my.yaml <tool>`.
- List all flags with `python run.py detect -h` or `python run.py calibrate collect -h`.
- The GUI has its own settings (**File** menu), including the board. It does not read `config.yaml`.

## Code layout

```
run.py, config.yaml   CLI entry point and its parameters
tool.py               GUI entry point
tool/cli/             CLI commands
tool/gui/             GUI (PySide6)
tool/engine/          shared detection, calibration and view-quality code
outputs/              results (gitignored)
```
