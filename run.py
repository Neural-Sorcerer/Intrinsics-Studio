"""Intrinsics Studio - CLI entry point.

    python run.py calibrate collect      # 1. record images from a camera
    python run.py calibrate calibrate    # 2. compute the intrinsics
    python run.py detect                 # 3. check them on a live view or saved images

Parameters come from ``configs/config.yaml``, plus ``configs/<camera>.yaml`` with
``--config <camera>``. CLI flags override them. See README.md.
"""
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
    parser.add_argument("--config", metavar="NAME",
                        help=f"Camera config from {cli_config.CONFIG_DIR}/ (name or path), applied on top of "
                             f"{cli_config.DEFAULT_CONFIG}; CLI flags override both.")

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
