'''
###########################################################################
Intrinsics Studio - single entry point
###########################################################################

Thin dispatcher over the tools in ``scripts/``. Each tool keeps its own CLI;
run.py only selects which one to run and forwards the remaining arguments.

    python run.py detect    --index 0 --resolution HD
    python run.py detect    --index data/ti_camera_input --save
    python run.py calibrate collect   --index 0 --use-quality-judge --auto-save
    python run.py calibrate calibrate --input-dir outputs/... --fisheye --undistort
    python run.py visualize --json ... --images ...

Use ``python run.py <tool> -h`` to see a tool's own options.

Parameters can also live in ``config.yaml`` (loaded automatically from the repo root,
or pass ``--config other.yaml``). A flag typed on the CLI overrides the config;
``--no-<flag>`` turns off a switch the config turned on.
'''
import sys
import logging
import argparse
from pathlib import Path
from time import time

# The simple CLI lives in tool/cli and shares the engine in tool/engine; put both on the
# import path so ``from scripts`` and ``from src`` resolve when launched from the repo root.
_TOOL_DIR = Path(__file__).resolve().parent / "tool"
sys.path.insert(0, str(_TOOL_DIR / "engine"))
sys.path.insert(0, str(_TOOL_DIR / "cli"))

from scripts import charuco_reader
from scripts import calibrate_camera
from scripts import visualize_corners
from scripts import cli_config


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("run")


class CharucoCalibrationPipeline:
    """Route a tool name to the matching script's ``main(argv)``."""

    def detect(self, argv, config):
        """Charuco detection on an image, an image folder, a video, or a camera."""
        charuco_reader.main(argv, config)

    def calibrate(self, argv, config):
        """Camera calibration: generate / collect / calibrate / filter."""
        calibrate_camera.main(argv, config)

    def visualize(self, argv, config):
        """Visualize saved calibration corners from a JSON file."""
        visualize_corners.main(argv, config)


def main():
    """Select a tool and forward the remaining CLI arguments to it."""
    pipeline = CharucoCalibrationPipeline()
    tools = {
        "detect":    pipeline.detect,
        "calibrate": pipeline.calibrate,
        "visualize": pipeline.visualize,
    }

    parser = argparse.ArgumentParser(
        description="Intrinsics Studio - single entry point.",
        epilog="Everything after <tool> is forwarded to that tool; "
               "try `python run.py <tool> -h` for its own options.",
    )
    parser.add_argument("tool", choices=list(tools), help="Which tool to run.")
    parser.add_argument("--config", metavar="PATH",
                        help=f"YAML config (default: {cli_config.DEFAULT_CONFIG} if present); CLI flags override it.")

    # Parse only the tool name; forward the rest verbatim to the chosen tool so
    # its own argparse (including sub-commands) sees exactly what it expects.
    config_path, argv = cli_config.pop_config_path(sys.argv[1:])
    args = parser.parse_args(argv[:1])
    tools[args.tool](argv[1:], cli_config.load_tool_config(config_path, args.tool))


if __name__ == '__main__':
    start_time = time()
    main()
    end_time = time()

    elapsed_seconds = int(end_time - start_time)
    hours = elapsed_seconds // 3600
    minutes = (elapsed_seconds % 3600) // 60

    logger.info(f"Total execution time: {hours}h {minutes}m")
