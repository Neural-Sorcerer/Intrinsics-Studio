"""Camera calibration script using Charuco boards.

This script provides a command-line interface for calibrating cameras using Charuco boards.
It can be used to collect calibration data, perform calibration, and save calibration parameters.
"""
# === Standard Libraries ===
import os
import glob
import json
import logging
import argparse
from typing import *
from time import time
from datetime import datetime
from collections import deque

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local Modules ===
from utils import util
from scripts import cli_config, session
from src.calibration import CameraCalibrator, MIN_CORNERS_PER_VIEW
from utils.data_judgment import DataQualityJudge, CalibrationSample
from src.charuco_detector import CharucoDetector
from configs.config import Resolution, CharucoBoardConfig, DetectorConfig, CharucoDetectorConfig, millimeters


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logging = logging.getLogger(__name__)
np.set_printoptions(suppress=True, precision=14)

FPS_WINDOW = 30     # frames averaged by the FPS readout


def _session_dir(output_dir: str, name: Optional[str] = None) -> str:
    """Resolve a fresh timestamped session folder under ``output_dir``.

    Each run collects into its own subfolder so a re-run can never silently
    overwrite (or mix into) a previous session. The folder is NOT created here -
    it is created lazily on the first save, so aborted runs leave nothing behind.

    Args:
        output_dir: Root output directory from the CLI.
        name: Optional suffix: ``session_<timestamp>_<name>``

    Returns:
        The session folder path.
    """
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return os.path.join(output_dir, f"session_{stamp}_{name}" if name else f"session_{stamp}")


def _lock_focus(cap: cv2.VideoCapture) -> None:
    """Disable autofocus for the collection session (best effort).

    Autofocus physically changes the lens' focal length between frames, so a set
    collected with it enabled mixes several different cameras into one
    calibration. Some drivers expose no focus control at all - hence best effort.

    Args:
        cap: The opened capture device.
    """
    if cap.set(cv2.CAP_PROP_AUTOFOCUS, 0):
        logging.info("🔒 Autofocus disabled for the session")
    else:
        logging.warning("⚠️ Could not disable autofocus — if the lens has AF, fix the focus manually")


def _write_session_metadata(
    session_dir: str,
    args: argparse.Namespace,
    resolution: Tuple[int, int],
    frame_count: int,
    collection: Dict[str, Any],
) -> None:
    """Record what the session was collected with, in its ``report/`` subfolder.

    Without this, nothing ties the images to the board geometry / camera they
    were collected with, and calibrating them later means re-typing (and
    possibly mis-typing) the board parameters.

    Args:
        session_dir: The session folder the images were saved into.
        args: CLI arguments (board geometry lives here).
        resolution: The ACTUAL capture resolution.
        frame_count: Number of saved images.
        collection: Mode-specific collection settings to record.
    """
    metadata = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "frame_count": frame_count,
        "camera": {
            "index": args.index,
            "resolution": list(resolution),
        },
        "board": {
            "board_id": args.board_id,
            "x_squares": args.x_squares,
            "y_squares": args.y_squares,
            "square_length": args.square_length,
            "marker_length": args.marker_length,
        },
        "collection": collection,
    }
    report_dir = os.path.join(session_dir, "report")
    os.makedirs(report_dir, exist_ok=True)
    path = os.path.join(report_dir, "metadata.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=4)
    logging.info(f"📝 Session metadata saved to {path}")


def collect_calibration_images(args: argparse.Namespace,
                               detector: CharucoDetector,
                               resolution: Tuple[int, int] = Resolution.FHD) -> None:
    """Collect calibration images from a camera.

    Args:
        args: Command-line arguments
        detector: CharucoDetector instance
        resolution: Resolution for video capture
    """
    logging.info(f"⭐ ───────────── Collecting Calibration Images ───────────── ⭐")

    # Each run collects into its own timestamped subfolder (created on first save)
    session_dir = _session_dir(args.output_dir, args.session_name)
    logging.info(f"Session folder: {session_dir}")

    # Open camera or video file
    # Capture-card camera (SG5/SH3): raw UYVY, decoded in util.read_frame
    uyvy = args.index.isdigit() and util.is_capture_card(args.index)
    if args.index.isdigit():
        # If it's an integer, it's a camera index
        cap = cv2.VideoCapture(int(args.index), cv2.CAP_V4L2)
        if uyvy:
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        else:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        _lock_focus(cap)
    else:
        # If it's a string, it's a video file path
        cap = cv2.VideoCapture(args.index)

    if not cap.isOpened():
        logging.error(f"❌ Cannot open camera {args.index}")
        return

    # Record the size the camera actually delivers (it may ignore the request)
    actual_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or resolution[0],
                   int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or resolution[1])

    # Create window
    winname = "Calibration Image Collection"
    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(winname, width=Resolution.HD[0], height=Resolution.HD[1])

    logging.info("⚠️ Press 's' to save an image or 'q' to quit the process!")

    frame_id = 0
    save_time = 0
    for frame, detection, _ in util.stream_frames(cap, uyvy, detector.detect_board):
        # Make a copy for visualization
        display_frame = frame.copy()

        charuco_corners, charuco_ids, marker_corners, marker_ids = detection

        # Visualization
        if marker_corners:
            detector.draw_detected_markers_pretty(display_frame, marker_corners, marker_ids)

        if (charuco_corners is not None) and (len(charuco_corners) > 0):
            detector.draw_detected_corners(display_frame, charuco_corners, charuco_ids)

            # Show number of detected corners
            cv2.putText(
                display_frame,
                f"Detected corners: {len(charuco_corners)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
        else:
            # Show warning
            cv2.putText(
                display_frame,
                "No corners detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

        # Show saved flag
        if (time() - save_time) < 1:
            cv2.putText(
                display_frame,
                f"Image Saved",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

        # Show frame
        cv2.imshow(winname, display_frame)

        # Get key
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            # Only save if enough corners are detected to constrain a calibration
            if (charuco_corners is not None) and (len(charuco_corners) >= MIN_CORNERS_PER_VIEW):
                os.makedirs(session_dir, exist_ok=True)
                output_path = os.path.join(session_dir, f"calib_{frame_id:04d}.png")
                util.write_image(output_path, frame)
                logging.info(f"Saved {output_path} with {len(charuco_corners)} corners")
                frame_id += 1
                save_time = time()

            else:
                logging.warning(f"⚠️ Not enough corners detected (need ≥ {MIN_CORNERS_PER_VIEW}). Image not saved.")

    # Clean up
    cap.release()
    cv2.destroyAllWindows()

    if frame_id > 0:
        _write_session_metadata(session_dir, args, actual_size, frame_id, {"mode": "manual"})

    logging.info(f"✅ Collected {frame_id} calibration images")


def _screen_size(default: Tuple[int, int] = (1920, 1080)) -> Tuple[int, int]:
    """Best-effort desktop resolution, used to size the preview windows.

    Args:
        default: Fallback size when the screen cannot be queried (e.g. headless).

    Returns:
        The screen (width, height) in pixels.
    """
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return default


def collect_with_quality_assessment(
    args: argparse.Namespace,
    detector: CharucoDetector,
    resolution: Tuple[int, int] = Resolution.FHD
) -> None:
    """Collect calibration images with quality assessment and diversity filtering.

    Args:
        args: Command-line arguments
        detector: CharucoDetector instance
        resolution: Resolution for video capture
    """
    logging.info(f"⭐ ───────────── Collecting Images with Quality Assessment ───────────── ⭐")

    # Each run collects into its own timestamped subfolder (created on first save)
    session_dir = _session_dir(args.output_dir, args.session_name)
    logging.info(f"Session folder: {session_dir}")

    # Open camera or video file
    # Capture-card camera (SG5/SH3): raw UYVY, decoded in util.read_frame
    uyvy = args.index.isdigit() and util.is_capture_card(args.index)
    if args.index.isdigit():
        cap = cv2.VideoCapture(int(args.index), cv2.CAP_V4L2)
        if uyvy:
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        else:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        _lock_focus(cap)
    else:
        cap = cv2.VideoCapture(args.index)

    if not cap.isOpened():
        logging.error(f"❌ Cannot open camera {args.index}")
        return

    # Use the resolution the camera ACTUALLY delivers: a webcam silently ignores a
    # request it cannot honor (e.g. 720p hardware asked for UHD). Every metric is
    # normalized by this size, so a mismatch would corrupt all coverage scoring.
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if actual_w > 0 and actual_h > 0 and (actual_w, actual_h) != tuple(resolution):
        logging.warning(f"⚠️ Camera delivered {actual_w}x{actual_h}, not the requested "
                        f"{resolution[0]}x{resolution[1]} — using the actual size")
        resolution = (actual_w, actual_h)

    # Initialize data quality judge (board enables a live reprojection-error readout)
    judge = DataQualityJudge(
        image_size=resolution,
        board=detector.board_config.board,
        min_sharpness=args.min_sharpness,
        target_samples=args.target_samples
    )

    # One mouse-resizable window: the camera view with the guidance panel
    # concatenated on its right, and the full report stacked below it.
    # KEEPRATIO keeps the whole frame undistorted.
    win = "Charuco Calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    # Size the window to fill the screen at the stacked view's aspect ratio: the
    # camera frame + a panel strip on top, and the report (a 13.5:6.0 figure
    # resized to the same width) stacked below.
    screen_w, screen_h = _screen_size()
    panel_nat_w, panel_nat_h = 460, 900
    combined_w = resolution[0] + int(panel_nat_w * resolution[1] / panel_nat_h)
    report_h = int(combined_w / (13.5 / 6.0))
    combined_h = resolution[1] + report_h
    fit = min((screen_w - 40) / combined_w, (screen_h - 80) / combined_h)
    cv2.resizeWindow(win, max(640, int(combined_w * fit)), max(480, int(combined_h * fit)))
    cv2.moveWindow(win, 20, 20)

    logging.info("⚠️ Keys: 's' save | 'h' heatmap tint | 'm' toggle report strip | 'q' quit")

    frame_id = 0
    show_heatmap = False
    show_report = True
    ticks = deque(maxlen=FPS_WINDOW)

    for frame, detection, behind in util.stream_frames(cap, uyvy, detector.detect_board):
        # Measured loop FPS over the last frames (wall clock), not the camera's nominal rate
        now = time()
        ticks.append(now)
        fps = (len(ticks) - 1) / (now - ticks[0]) if len(ticks) > 1 else 0.0

        charuco_corners, charuco_ids, marker_corners, marker_ids = detection

        # Evaluate the current view (read-only — does not commit the sample)
        sample = None
        if (charuco_corners is not None) and (len(charuco_corners) > 0):
            sample = judge.evaluate(charuco_corners, charuco_ids, timestamp=now, image=frame)

        # Every frame is judged, but after a stall only the newest one is drawn, to catch up
        key = 0xFF
        if not behind:
            display_frame = frame.copy()

            # Pretty overlay: amber markers + green black-edged corner dots (+ ids)
            if marker_corners:
                detector.draw_detected_markers_pretty(display_frame, marker_corners, marker_ids)
            if (charuco_corners is not None) and (len(charuco_corners) > 0):
                detector.draw_detected_corners(display_frame, charuco_corners, charuco_ids)

            # The live frame + guidance panel always stay on top. By default the full
            # report is stacked below, resized to the top view's width; 'm' toggles that
            # strip off for an unobstructed, larger camera-only view.
            cam = judge.render_frame(display_frame, sample, show_heatmap=show_heatmap, fps=fps)
            panel_nat = judge.render_panel(sample)
            ph = cam.shape[0]
            pw = max(1, int(panel_nat.shape[1] * ph / panel_nat.shape[0]))
            panel = cv2.resize(panel_nat, (pw, ph), interpolation=cv2.INTER_AREA)
            top = np.hstack([cam, panel])

            if show_report:
                report = judge.render_report_view()
                rw = top.shape[1]
                rh = max(1, int(report.shape[0] * rw / report.shape[1]))
                report = cv2.resize(report, (rw, rh), interpolation=cv2.INTER_AREA)
                view = np.vstack([top, report])
            else:
                view = top
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF

        # Handle keys
        save_request = (key == ord('s')) or (args.auto_save and sample is not None and sample.is_accepted)

        if key == ord('q'):
            break
        elif key == ord('h'):
            show_heatmap = not show_heatmap
        elif key == ord('m'):
            show_report = not show_report
        elif save_request:
            if sample is not None and sample.is_accepted:
                os.makedirs(session_dir, exist_ok=True)
                output_path = os.path.join(session_dir, f"calib_{frame_id:04d}.png")
                util.write_image(output_path, frame)
                judge.commit(sample)  # only now is the view recorded into coverage
                logging.info(f"✅ Saved {output_path}")
                frame_id += 1
            elif sample is not None:
                logging.warning(f"⚠️ Not saved — {sample.reject_reason}")
            else:
                logging.warning("⚠️ Not saved — no board detected")

    # Cleanup and generate reports
    cap.release()
    cv2.destroyAllWindows()
    judge.close()  # retire the background calibration worker

    # A session that kept nothing writes nothing (no empty folders, no reports)
    if frame_id == 0:
        logging.info("Collection ended with no kept views — nothing written")
        return

    # Reports live in their own subfolder so the images stay a clean dataset
    # (the calibrate mode globs `*.png` and must never swallow a heatmap).
    report_dir = os.path.join(session_dir, "report")
    os.makedirs(report_dir, exist_ok=True)

    heatmap_path = os.path.join(report_dir, "final_heatmap.png")
    judge.generate_heatmap(heatmap_path)

    summary_path = os.path.join(report_dir, "collection_summary.json")
    judge.export_summary(summary_path)

    _write_session_metadata(session_dir, args, resolution, frame_id, {
        "mode": "quality",
        "target_samples": args.target_samples,
        "min_sharpness": args.min_sharpness,
    })

    progress = judge.get_progress_info()
    logging.info(f"🎯 Collection complete: {progress['accepted_samples']} diverse samples")

    if progress['is_sufficient']:
        logging.info("✅ Sufficient diverse samples for calibration!")
    else:
        logging.warning(f"⚠️ Consider collecting more samples (target: {judge.target_samples})")


def filter_existing_dataset(args: argparse.Namespace, detector: CharucoDetector) -> None:
    """Filter an existing dataset to remove redundant samples.

    Args:
        args: Command-line arguments
        detector: CharucoDetector instance (uses the board from the CLI args)
    """
    logging.info(f"⭐ ───────────── Filtering Existing Dataset ───────────── ⭐")

    from time import time
    import shutil

    if os.path.isdir(args.output_dir) and os.listdir(args.output_dir):
        logging.error(f"❌ {args.output_dir} already has data, nothing was written. "
                      f"Move or delete it, or pass another --output-dir")
        return

    # Find all images in input directory, skipping generated reports (heatmaps
    # etc.) in `report/` and `--undistort` results in `undistorted/`.
    image_files = sorted(
        path
        for pattern in ("*.png", "*.jpg", "*.jpeg")
        for path in glob.glob(os.path.join(args.input_dir, "**", pattern), recursive=True)
        if not {"report", "undistorted"} & set(os.path.normpath(path).split(os.sep))
    )

    if not image_files:
        logging.error(f"❌ No images found in {args.input_dir}")
        return

    logging.info(f"Found {len(image_files)} images to filter")

    # Initialize quality judge
    sample_image = cv2.imread(image_files[0])
    image_size = (sample_image.shape[1], sample_image.shape[0])

    judge = DataQualityJudge(
        image_size=image_size,
        target_samples=args.target_samples
    )

    # Process all images and create samples
    samples = []
    for i, image_file in enumerate(image_files):
        logging.info(f"Processing {i+1}/{len(image_files)}: {os.path.basename(image_file)}")

        image = cv2.imread(image_file)
        if image is None:
            continue

        # Detect corners
        charuco_corners, charuco_ids, _, _ = detector.detect_board(image)

        if charuco_corners is not None and len(charuco_corners) >= MIN_CORNERS_PER_VIEW:
            sample = judge.evaluate(charuco_corners, charuco_ids, image_file, time())
            samples.append(sample)

    # Filter samples for diversity
    filtered_samples = judge.filter_existing_dataset(samples)

    # Create output directory and copy filtered images (keeping each source
    # file's own extension — copy2 does not transcode formats)
    os.makedirs(args.output_dir, exist_ok=True)

    for i, sample in enumerate(filtered_samples):
        src_path = sample.image_path
        ext = os.path.splitext(src_path)[1] or ".png"
        dst_path = os.path.join(args.output_dir, f"filtered_{i:04d}{ext}")

        # Copy image
        shutil.copy2(src_path, dst_path)

    # Generate reports into their own subfolder, away from the image dataset
    report_dir = os.path.join(args.output_dir, "report")
    os.makedirs(report_dir, exist_ok=True)

    heatmap_path = os.path.join(report_dir, "filtered_heatmap.png")
    judge.generate_heatmap(heatmap_path)

    summary_path = os.path.join(report_dir, "filter_summary.json")
    judge.export_summary(summary_path)

    # Keep the board/camera record with the images, so they can be calibrated like a session
    metadata_path = os.path.join(args.input_dir, "report", "metadata.json")
    if os.path.exists(metadata_path):
        shutil.copy2(metadata_path, report_dir)

    logging.info(f"🎯 Filtering complete: {len(image_files)} -> {len(filtered_samples)} images")
    logging.info(f"📊 Reports saved: {heatmap_path}, {summary_path}")


def calibrate_from_images(args: argparse.Namespace, detector: CharucoDetector) -> Optional[CameraCalibrator]:
    """Calibrate camera from collected images.

    Args:
        args: Command-line arguments
        detector: CharucoDetector instance

    Returns:
        CameraCalibrator instance if calibration was successful, None otherwise
    """
    logging.info(f"⭐ ───────────── Camera Calibration ───────────── ⭐")
    
    # Create calibrator
    calibrator = CameraCalibrator(detector, fisheye=args.fisheye, wide_fov=args.wide_fov,
                                  min_sharpness=args.min_sharpness)

    # Add calibration images
    num_images = calibrator.add_calibration_images_from_directory(
        directory=args.input_dir,
        pattern=args.pattern
    )

    if num_images == 0:
        logging.error(f"❌ No calibration images found")
        return None

    # Perform calibration
    if not calibrator.calibrate():
        logging.error("❌ Calibration failed")
        return None

    # Save calibration parameters
    if not calibrator.save_calibration_parameters(args.output_file):
        logging.error("❌ Failed to save calibration parameters")

    # Save calibration debug data to JSON
    json_output_file = os.path.splitext(args.output_file)[0] + "_corners.json"
    if not calibrator.save_calibration_json(json_output_file):
        logging.error("❌ Failed to save calibration JSON data")

    # Show calibration metrics
    metrics = calibrator.get_calibration_metrics()
    calibrator.show_calibration_metrics(metrics)

    return calibrator


def test_calibration(args: argparse.Namespace, calibrator: CameraCalibrator) -> None:
    """Test calibration by undistorting images.

    Args:
        args: Command-line arguments
        calibrator: CameraCalibrator instance
    """
    # Create output directory
    logging.info(f"⭐ ───────────── Applying Undistortion ───────────── ⭐")
    
    undistort_dir = os.path.join(os.path.dirname(args.output_file), "undistorted")
    os.makedirs(undistort_dir, exist_ok=True)

    # Get all images (skipping generated `report/` and `undistorted/` subfolders)
    image_files = sorted(
        path
        for path in glob.glob(os.path.join(args.input_dir, "**", args.pattern), recursive=True)
        if not {"report", "undistorted"} & set(os.path.normpath(path).split(os.sep))
    )

    if not image_files:
        logging.warning(f"⚠️ No images found in {args.input_dir} matching pattern {args.pattern}")
        return

    # Undistort each image
    for i, image_file in enumerate(image_files):
        logging.info(f"Undistorting {image_file}")
        image = cv2.imread(image_file)

        if image is None:
            logging.warning(f"⚠️ Could not read image {image_file}")
            continue

        # Undistort (undistort_image returns the image and the new camera matrix)
        undistorted, _ = calibrator.undistort_image(image, args.balance, args.simple)

        # Save undistorted image
        output_path = os.path.join(undistort_dir, f"undistorted_{i:04d}.png")
        cv2.imwrite(output_path, undistorted)

    logging.info(f"✅ Undistorted images saved to {undistort_dir}")


def _describe_board(board: Dict[str, Any]) -> str:
    """Format board arguments for the log, with lengths in mm."""
    marker = board["marker_length"]
    marker_text = "auto" if marker is None else f"{marker * 1000:g} mm"
    return (f"id {board['board_id']}, {board['x_squares']}x{board['y_squares']} squares, "
            f"square {board['square_length'] * 1000:g} mm, marker {marker_text}")


def main(argv: Optional[List[str]] = None, config: Optional[dict] = None) -> None:
    """Main function (``config``: values from the YAML config)."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Camera calibration using Charuco boards")

    # Common arguments
    parser.add_argument('--board-id', type=int, default=0, help='Charuco board ID')
    parser.add_argument('--x-squares', type=int, default=7, help='Number of squares in X direction')
    parser.add_argument('--y-squares', type=int, default=7, help='Number of squares in Y direction')
    parser.add_argument('--square-length', type=millimeters, default='100', help='Square length in mm')
    parser.add_argument('--marker-length', type=millimeters, default=None, help='Marker length in mm (default: 75%% of square length)')

    # Subparsers for different modes
    subparsers = parser.add_subparsers(dest='mode', help='Operation mode')

    # Generate board mode
    generate_parser = subparsers.add_parser('generate', help='Generate Charuco board image')
    generate_parser.add_argument('--output-file', type=str, default='charuco_board.png', help='Output file for board image')
    generate_parser.add_argument('--pixels-per-square', type=int, default=300, help='Pixels per square')
    generate_parser.add_argument('--margin-percent', type=float, default=0.05, help='Margin around the board as a percentage (0.05 = 5%%) of the minimum grid dimension')

    # Collect mode
    collect_parser = subparsers.add_parser('collect', help='Collect calibration images')
    collect_parser.add_argument('--index', type=str, default="0", help='Camera index or video file path')
    collect_parser.add_argument('--output-dir', type=str, default='outputs/calibration_images', help='Directory that receives the session_<timestamp>[_<name>] folders')
    collect_parser.add_argument('--session-name', type=str, default=None, help='Suffix for the session folder: session_<timestamp>_<name>')
    collect_parser.add_argument('--resolution', type=str, default='HD', choices=['SS', 'SD', 'HD', 'FHD', 'UHD', 'OMS', 'SG5', 'SH3', 'DMS', 'SN2'], help='Camera resolution')
    collect_parser.add_argument('--target-samples', type=int, default=50, help='Target number of diverse samples')
    collect_parser.add_argument('--min-sharpness', type=float, default=400.0, help='Reject blurry/motion-blurred views below this focus score (variance of Laplacian); raise it if you move fast, set 0 to disable')
    collect_parser.add_argument('--use-quality-judge', action='store_true', help='Use data quality assessment during collection')
    collect_parser.add_argument('--auto-save', action='store_true', help='Automatically save good quality samples')

    # Calibrate mode
    calibrate_parser = subparsers.add_parser('calibrate', help='Calibrate camera from images')
    session.add_session_args(calibrate_parser)
    calibrate_parser.add_argument('--input-dir', type=str, default=None, help='Image folder to use instead of --session')
    calibrate_parser.add_argument('--pattern', type=str, default='*.png', help='File pattern for calibration images')
    calibrate_parser.add_argument('--output-file', type=str, default=None, help='Output file for calibration parameters (default: <session>/calib/calibration.xml)')
    calibrate_parser.add_argument('--fisheye', action='store_true', help='Assume fisheye camera model')
    calibrate_parser.add_argument('--wide-fov', action='store_true', help='Fisheye with FoV > ~160 deg (e.g. SH3): seed K from a central pinhole fit and drop corners > 85 deg off-axis (requires --fisheye)')
    calibrate_parser.add_argument('--min-sharpness', type=float, default=0.0, help='Skip images below this focus score (same score as in collect); 0 = use all images')
    calibrate_parser.add_argument('--undistort', action='store_true', help='Test calibration by undistorting images')
    calibrate_parser.add_argument('--balance', type=float, default=0.0, help='Balance value for undistortion (0.0 = crop, 1.0 = stretch)')
    calibrate_parser.add_argument('--simple', action='store_true', help='Use simple undistortion (no remapping)')

    # Filter mode
    filter_parser = subparsers.add_parser('filter', help='Filter existing dataset for diversity')
    session.add_session_args(filter_parser)
    filter_parser.add_argument('--input-dir', type=str, default=None, help='Image folder to use instead of --session')
    filter_parser.add_argument('--output-dir', type=str, default=None, help='Output directory for filtered images (default: outputs/filtered_images/<session>)')
    filter_parser.add_argument('--target-samples', type=int, default=50, help='Target number of diverse samples')

    cli_config.configure(parser, config, "calibrate")
    args = parser.parse_args(argv)
    if args.mode == 'calibrate' and args.wide_fov and not args.fisheye:
        parser.error('--wide-fov requires --fisheye')

    if args.mode in ('calibrate', 'filter'):
        input_dir = args.input_dir or session.require_session(args)
        logging.info(f"📁 Session: {input_dir}")

        # The board recorded with the images beats the config; a flag typed on the CLI beats both
        board = session.load_board(input_dir)
        if board:
            configured = {key: getattr(args, key) for key in board}
            parser.set_defaults(**board)
            args = parser.parse_args(argv)
            used = {key: getattr(args, key) for key in board}
            if used != configured:
                logging.warning(f"⚠️ Using the board recorded in the session: {_describe_board(used)} "
                                f"(config: {_describe_board(configured)})")
        else:
            logging.warning("⚠️ No report/metadata.json with the images - using the board from the config")

        args.input_dir = input_dir
        if args.mode == 'calibrate':
            args.output_file = args.output_file or os.path.join(input_dir, "calib", "calibration.xml")
        else:
            args.output_dir = args.output_dir or os.path.join("outputs/filtered_images", os.path.basename(os.path.normpath(input_dir)))

    # Create configurations
    board_config = CharucoBoardConfig(
        board_id=args.board_id,
        x_squares=args.x_squares,
        y_squares=args.y_squares,
        square_length=args.square_length,
        marker_length=args.marker_length
    )
    detector_config = DetectorConfig()
    charuco_detector_config = CharucoDetectorConfig()

    # Create detector
    detector = CharucoDetector(args, board_config, detector_config, charuco_detector_config)

    # Handle different modes
    if args.mode == 'collect':
        # Get resolution
        resolution = getattr(Resolution, args.resolution)

        if args.use_quality_judge:
            collect_with_quality_assessment(args, detector, resolution)
        else:
            collect_calibration_images(args, detector, resolution)

    elif args.mode == 'calibrate':
        calibrator = calibrate_from_images(args, detector)

        if calibrator and args.undistort:
            test_calibration(args, calibrator)

    elif args.mode == 'generate':
        detector.save_board_image(args.output_file,
                                  pixels_per_square=args.pixels_per_square,
                                  margin_percent=args.margin_percent)

    elif args.mode == 'filter':
        filter_existing_dataset(args, detector)

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
