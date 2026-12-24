"""Find a collection session and what belongs to it: its calibration and its board.

A session is a ``session_<timestamp>[_<name>]/`` folder written by ``calibrate collect``.
"""
# === Standard Libraries ===
import os
import glob
import json
import argparse
from typing import *

SESSION_GLOB = "session_????-??-??_??-??-??"
BOARD_KEYS = ("board_id", "x_squares", "y_squares", "square_length", "marker_length")


def add_session_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--session`` (and the hidden ``--sessions-dir``, filled from ``collect.output_dir``)."""
    parser.add_argument('--session', type=str, default=None,
                        help='Session folder, or a session name to take its newest session (default: newest session of the configured camera)')
    parser.add_argument('--sessions-dir', type=str, default='outputs/calibration_images', help=argparse.SUPPRESS)


def find_session(args: argparse.Namespace) -> Optional[str]:
    """Resolve ``--session`` to a folder: a path, else the newest session with that name (or of any name)."""
    if args.session:
        for path in (args.session, os.path.join(args.sessions_dir, args.session)):
            if os.path.isdir(path):
                return os.path.normpath(path)
    suffix = f"_{glob.escape(args.session)}" if args.session else "*"
    matches = glob.glob(os.path.join(glob.escape(args.sessions_dir), SESSION_GLOB + suffix))
    return max(matches, default=None)  # the timestamp in the name sorts chronologically


def require_session(args: argparse.Namespace) -> str:
    """Like :func:`find_session`, but stop with an error when there is none."""
    path = find_session(args)
    if path is None:
        raise SystemExit(f"❌ No session '{args.session or 'any'}' in {args.sessions_dir}")
    return path


def find_calibration(session_dir: str) -> Optional[str]:
    """Return the session's intrinsics .xml: ``calib/`` first, then other ``calib*/`` folders."""
    matches = glob.glob(os.path.join(glob.escape(session_dir), "calib*", "calibration.xml"))
    return min(matches, default=None)


def load_board(session_dir: str) -> Dict[str, Any]:
    """Return the board the session was collected with (empty without ``report/metadata.json``)."""
    path = os.path.join(session_dir, "report", "metadata.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        board = json.load(f).get("board", {})
    return {key: board[key] for key in BOARD_KEYS if key in board}
