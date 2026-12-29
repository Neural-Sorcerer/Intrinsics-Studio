"""Camera calibration module using Charuco boards.

This module provides functionality for calibrating cameras using Charuco boards.
It includes functions for collecting calibration data, performing calibration,
and saving/loading calibration parameters.
"""
# === Standard Libraries ===
import os
import re
import glob
import json
import logging
from typing import *
from datetime import datetime
import xml.etree.ElementTree as ET

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local Modules ===
from utils.data_judgment import DataQualityJudge

# A view with very few corners barely constrains the model but adds noise; this
# matches the DataQualityJudge's default `min_corners` so collection and
# calibration agree on what a usable view is.
MIN_CORNERS_PER_VIEW = 8

# Outlier pruning: after each fit, views whose per-view RMS exceeds
# max(PRUNE_MEDIAN_FACTOR * median, PRUNE_MIN_ERROR_PX) are dropped and the
# calibration is re-run. Never prunes below KEEP_FRACTION of the initial views
# (or 4 views absolute) so a noisy set cannot prune itself to nothing.
PRUNE_MEDIAN_FACTOR = 2.0
PRUNE_MIN_ERROR_PX = 0.5
PRUNE_KEEP_FRACTION = 0.7
PRUNE_MAX_ITERATIONS = 5

# Wide-FoV fisheye (FoV > ~160 deg, opt-in via `wide_fov`): cv2.fisheye cannot model
# points >= 90 deg off-axis (behind the image plane), and its default initial
# f = max(w, h) / pi makes the extrinsic init fail ("fabs(norm_u1) > 0"). So K is
# seeded from a pinhole fit on corners within WIDE_FOV_SEED_RADIUS * min(w, h) of
# the centre, and corners further than WIDE_FOV_MAX_THETA_DEG off-axis are dropped.
WIDE_FOV_MAX_THETA_DEG = 85.0
WIDE_FOV_SEED_RADIUS = 0.4
WIDE_FOV_SEED_MAX_VIEWS = 50   # evenly spaced subset: the seed only needs a rough K, and the pinhole fit slows sharply with views


class CameraCalibrator:
    """Class for calibrating cameras using Charuco boards."""

    def __init__(self, detector: object = None, fisheye: bool = False, wide_fov: bool = False,
                 min_sharpness: float = 0.0):
        """Initialize the CameraCalibrator.

        Args:
            detector: CharucoDetector instance
            fisheye: Whether to use fisheye camera model (default: False for pinhole)
            wide_fov: Fisheye with FoV > ~160 deg: seed K and drop corners too far off-axis
            min_sharpness: Skip images below this focus score (same score as in collection); 0 disables
        """
        self.detector = detector
        self.fisheye = fisheye
        self.wide_fov = wide_fov
        self.min_sharpness = min_sharpness
        self._fisheye_guess = None  # initial K for cv2.fisheye.calibrate (wide_fov only)
        self.all_ids = []           # All detected IDs
        self.all_corners = []       # All detected corners
        self.all_image_names = []   # All image names
        self.image_size = None      # Image size (width, height)

        # Calibration data samples for JSON
        self.calibration_samples = []

        # Calibration results
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        self.std_deviations_intrinsics = None
        self.std_deviations_extrinsics = None
        self.per_view_errors = None
        self.reprojection_error = None
        self.kept_view_names = []    # views used by the final fit
        self.pruned_views = []       # (image_name, per-view RMS or None) dropped as outliers

    def add_calibration_image(self, image: np.ndarray, image_name: str = None) -> bool:
        """Add an image for calibration.

        Args:
            image: Input image
            image_name: Name of the image file (optional)

        Returns:
            True if the image was added, False if it was skipped
        """
        # Store image size
        if self.image_size is None:
            self.image_size = (image.shape[1], image.shape[0])
        elif self.image_size != (image.shape[1], image.shape[0]):
            logging.warning("⚠️ Image size does not match previous images. Skipping.")
            return False

        # Detect Charuco board
        charuco_corners, charuco_ids, _, _ = self.detector.detect_board(image)

        # Check if corners were detected
        if charuco_corners is None or len(charuco_corners) < MIN_CORNERS_PER_VIEW:
            logging.warning(f"⚠️ Not enough corners detected in image "
                            f"(need ≥ {MIN_CORNERS_PER_VIEW}).")
            return False

        if self.min_sharpness > 0:
            sharpness = DataQualityJudge.sharpness(image, charuco_corners)
            if sharpness < self.min_sharpness:
                logging.info(f"🌫️ Skipped {image_name}: sharpness {sharpness:.0f} < {self.min_sharpness:g}")
                return False

        # Add corners and IDs to lists
        self.all_corners.append(charuco_corners)
        self.all_ids.append(charuco_ids)
        
        # Add image name
        if image_name is None:
            image_name = f"image_{len(self.all_corners)-1}"
        self.all_image_names.append(image_name)
        
        return True

    def add_calibration_images_from_directory(self, directory: str, pattern: str = "*.png") -> int:
        """Add all images in a directory for calibration.

        Args:
            directory: Directory containing calibration images
            pattern: File pattern to match

        Returns:
            Number of images successfully added
        """
        logging.info(f"⭐ ───────────── Adding Images for Calibration ───────────── ⭐")
        
        # Get all image files in directory; skip generated outputs: reports (heatmaps etc.)
        # in `report/` and `--undistort` results in `undistorted/` (a different camera model).
        image_files = sorted(
            f for f in glob.glob(os.path.join(directory, "**", pattern), recursive=True)
            if not {"report", "undistorted"} & set(os.path.normpath(f).split(os.sep))
        )

        if not image_files:
            logging.warning(f"⚠️ No images found in {directory} matching pattern {pattern}")
            return 0

        # Add each image
        count = 0
        for image_file in image_files:
            logging.info(f"Processing {image_file}")
            image = cv2.imread(image_file)

            if image is None:
                logging.warning(f"⚠️ Could not read image {image_file}")
                continue

            if self.add_calibration_image(image, image_name=os.path.basename(image_file)):
                count += 1

        logging.info(f"✅ Added {count}/{len(image_files)} images for calibration")
        return count

    def calibrate(self) -> bool:
        """Perform camera calibration with per-view outlier pruning.

        Fits the model (``cv2.calibrateCameraExtended`` for pinhole,
        ``cv2.fisheye.calibrate`` for fisheye), then iteratively drops views whose
        per-view reprojection RMS is an outlier and refits. Populates
        ``per_view_errors`` (and ``std_deviations_*`` for pinhole) and keeps
        ``calibration_samples`` aligned with the views actually used.

        Returns:
            True if calibration was successful, False otherwise
        """
        if not self.all_corners or not self.all_ids:
            logging.error(f"❌ No calibration data available")
            return False

        if self.image_size is None:
            logging.error(f"❌ Image size not set")
            return False

        # Prepare object points (3D points in real-world space)
        board = self.detector.board_config.board

        objpoints = []
        imgpoints = []
        samples = []
        view_names = []

        for corners, ids, image_name in zip(self.all_corners, self.all_ids, self.all_image_names):
            if (corners is not None) and (ids is not None) and (len(corners) >= MIN_CORNERS_PER_VIEW):
                # Get object points for detected corners
                obj_pts, img_pts = board.matchImagePoints(corners, ids)
                if (obj_pts is not None) and (img_pts is not None):
                    objpoints.append(obj_pts.reshape(-1, 1, 3))
                    imgpoints.append(img_pts.reshape(-1, 1, 2))
                    view_names.append(image_name)

                    # Store sample for JSON
                    samples.append({
                        "image": image_name,
                        "keypoints": np.hstack((img_pts.reshape(-1, 2), ids.reshape(-1, 1))).tolist()
                    })

        if len(objpoints) < 3:
            logging.error(f"❌ Not enough valid images for calibration")
            return False

        if self.fisheye and self.wide_fov:
            objpoints, imgpoints, view_names, samples = self._clip_wide_fov(objpoints, imgpoints, view_names, samples)
            if len(objpoints) < 3:
                logging.error(f"❌ Not enough valid images left after the wide-FoV corner clipping")
                return False

        model = "Fisheye" if self.fisheye else "Pinhole"
        logging.info(f"⭐ ───────────── Performing {model} Camera Calibration ───────────── ⭐")

        min_keep = max(4, int(np.ceil(PRUNE_KEEP_FRACTION * len(objpoints))))
        active = list(range(len(objpoints)))   # indices of the views still in the fit
        pruned: List[Tuple[str, Optional[float]]] = []

        try:
            for _ in range(PRUNE_MAX_ITERATIONS):
                obj = [objpoints[i] for i in active]
                img = [imgpoints[i] for i in active]
                names = [view_names[i] for i in active]

                if self.fisheye:
                    kept_local, rms, K, D, rvecs, tvecs = self._fit_fisheye(obj, img, names)
                    if len(kept_local) < len(active):
                        # CALIB_CHECK_COND rejected some views inside the fit
                        kept_set = set(kept_local)
                        pruned.extend((names[j], None) for j in range(len(active)) if j not in kept_set)
                        active = [active[j] for j in kept_local]
                        obj = [objpoints[i] for i in active]
                        img = [imgpoints[i] for i in active]
                    per_view = self._fisheye_per_view_errors(obj, img, rvecs, tvecs, K, D)
                    std_intrinsics = std_extrinsics = None
                else:
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
                    (
                        rms, K, D, rvecs, tvecs,
                        std_intrinsics, std_extrinsics, per_view
                    ) = cv2.calibrateCameraExtended(
                        objectPoints=obj,
                        imagePoints=img,
                        imageSize=self.image_size,
                        cameraMatrix=None,
                        distCoeffs=None,
                        flags=0,
                        criteria=criteria
                    )
                    per_view = np.asarray(per_view).ravel()

                # Keep the latest fit
                self.reprojection_error = rms
                self.camera_matrix = K
                self.dist_coeffs = D
                self.rvecs = rvecs
                self.tvecs = tvecs
                self.std_deviations_intrinsics = std_intrinsics
                self.std_deviations_extrinsics = std_extrinsics
                self.per_view_errors = per_view

                # One blurred/misdetected view silently degrades the whole fit:
                # drop clear per-view outliers and refit.
                threshold = max(PRUNE_MEDIAN_FACTOR * float(np.median(per_view)), PRUNE_MIN_ERROR_PX)
                outliers = [j for j in range(len(active)) if per_view[j] > threshold]
                if not outliers:
                    break
                if len(active) - len(outliers) < min_keep:
                    logging.warning(f"⚠️ Kept {len(outliers)} high-error views to preserve ≥ {min_keep} views")
                    break
                for j in outliers:
                    logging.info(f"🗑️ Pruned {view_names[active[j]]}: per-view RMS "
                                 f"{per_view[j]:.3f} px > {threshold:.3f} px")
                pruned.extend((view_names[active[j]], float(per_view[j])) for j in outliers)
                outlier_set = set(outliers)
                active = [active[j] for j in range(len(active)) if j not in outlier_set]

        except Exception as e:
            logging.error(f"❌ Calibration failed: {str(e)}")
            return False

        # Keep downstream artifacts aligned with the views the final fit used
        self.calibration_samples = [samples[i] for i in active]
        self.kept_view_names = [view_names[i] for i in active]
        self.pruned_views = pruned

        if self.fisheye:
            cond_K = np.linalg.cond(self.camera_matrix)
            logging.info(f"Condition number of camera matrix: {cond_K:.2e}")

            # Check if it's in the range 1e6 to 1e8
            if 1e6 <= cond_K <= 1e8:
                logging.warning("⚠️ Condition number is high - calibration may be unstable.")
            elif cond_K > 1e8:
                logging.error(f"❌ Condition number is extremely high - calibration likely invalid.")
            else:
                logging.info("✅ Condition number is within acceptable range.")

        if pruned:
            logging.info(f"✂️ Pruned {len(pruned)}/{len(objpoints)} outlier views")
        logging.info(f"✅ {model} calibration successful on {len(active)} views "
                     f"(RMS {self.reprojection_error:.4f} px).")
        self._log_sanity_checks()
        return True

    def _clip_wide_fov(
        self,
        objpoints: List[np.ndarray],
        imgpoints: List[np.ndarray],
        view_names: List[str],
        samples: List[dict],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[str], List[dict]]:
        """Seed K for a wide-FoV fisheye and drop corners too far off-axis to model.

        A pinhole fit on the central corners gives f and the principal point (stored in
        ``self._fisheye_guess``); corners further than ``f * WIDE_FOV_MAX_THETA_DEG`` from
        it are dropped, as are views left with fewer than MIN_CORNERS_PER_VIEW corners.

        Args:
            objpoints: Per-view object points
            imgpoints: Per-view image points
            view_names: Per-view image names
            samples: Per-view JSON samples (keypoints in the same order as imgpoints)

        Returns:
            The filtered ``(objpoints, imgpoints, view_names, samples)``; empty if the
            seed fit had too few central views
        """
        w, h = self.image_size
        centre = np.array([w / 2 - 0.5, h / 2 - 0.5])
        seed_radius = WIDE_FOV_SEED_RADIUS * min(w, h)
        seed_obj, seed_img = [], []
        for obj, img in zip(objpoints, imgpoints):
            near = np.linalg.norm(img.reshape(-1, 2) - centre, axis=1) < seed_radius
            if near.sum() >= MIN_CORNERS_PER_VIEW:
                seed_obj.append(obj[near].astype(np.float32))
                seed_img.append(img[near].astype(np.float32))
        if len(seed_obj) < 3:
            logging.error(f"❌ Wide-FoV: only {len(seed_obj)} views with ≥ {MIN_CORNERS_PER_VIEW} corners "
                          f"within {seed_radius:.0f} px of the centre - cannot seed K")
            return [], [], [], []

        step = max(1, len(seed_obj) // WIDE_FOV_SEED_MAX_VIEWS)
        seed_obj, seed_img = seed_obj[::step], seed_img[::step]
        _, K, _, _, _ = cv2.calibrateCamera(seed_obj, seed_img, self.image_size, None, None)
        K[0, 1] = 0.0
        self._fisheye_guess = K
        max_radius = K[0, 0] * np.radians(WIDE_FOV_MAX_THETA_DEG)
        principal = K[:2, 2]

        kept_obj, kept_img, kept_names, kept_samples = [], [], [], []
        dropped_corners = 0
        for obj, img, name, sample in zip(objpoints, imgpoints, view_names, samples):
            keep = np.linalg.norm(img.reshape(-1, 2) - principal, axis=1) < max_radius
            dropped_corners += int((~keep).sum())
            if keep.sum() >= MIN_CORNERS_PER_VIEW:
                kept_obj.append(obj[keep])
                kept_img.append(img[keep])
                kept_names.append(name)
                kept_samples.append({**sample, "keypoints": np.asarray(sample["keypoints"])[keep].tolist()})

        logging.info(f"🔭 Wide-FoV: seed f = {K[0, 0]:.1f} px from {len(seed_obj)} central views; dropped "
                     f"{dropped_corners} corners beyond {WIDE_FOV_MAX_THETA_DEG:.0f}° off-axis "
                     f"(r > {max_radius:.0f} px) and {len(objpoints) - len(kept_obj)} views left with "
                     f"< {MIN_CORNERS_PER_VIEW} corners")
        return kept_obj, kept_img, kept_names, kept_samples

    def _fit_fisheye(
        self,
        objpoints: List[np.ndarray],
        imgpoints: List[np.ndarray],
        view_names: List[str],
    ) -> Tuple[List[int], float, np.ndarray, np.ndarray, Any, Any]:
        """Run ``cv2.fisheye.calibrate``, dropping views its conditioning check rejects.

        With ``CALIB_CHECK_COND`` a single ill-conditioned view aborts the whole
        calibration ("Ill-conditioned matrix for input array N"); this parses the
        offending index out of the error message, drops that view and retries.

        Args:
            objpoints: Per-view object points
            imgpoints: Per-view image points
            view_names: Per-view image names (for logging)

        Returns:
            Tuple of (kept_indices, rms, K, D, rvecs, tvecs) where ``kept_indices``
            are indices into the input lists of the views that survived
        """
        flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC +
            cv2.fisheye.CALIB_CHECK_COND +
            cv2.fisheye.CALIB_FIX_SKEW
        )
        K0 = np.eye(3)
        if self._fisheye_guess is not None:
            flags += cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
            K0 = self._fisheye_guess
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
        kept = list(range(len(objpoints)))

        while len(kept) >= 4:
            try:
                rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
                    objectPoints=[objpoints[i] for i in kept],
                    imagePoints=[imgpoints[i] for i in kept],
                    image_size=self.image_size,
                    K=K0.copy(),
                    D=np.zeros((4, 1)),
                    flags=flags,
                    criteria=criteria
                )
                return kept, rms, K, D, rvecs, tvecs
            except cv2.error as e:
                match = re.search(r"input array (\d+)", str(e))
                if match is None:
                    raise
                bad = int(match.group(1))
                if bad >= len(kept):
                    raise
                logging.warning(f"⚠️ Dropping ill-conditioned view {view_names[kept[bad]]} (CALIB_CHECK_COND)")
                kept.pop(bad)

        raise RuntimeError("Too few views survived the fisheye conditioning check")

    @staticmethod
    def _fisheye_per_view_errors(
        objpoints: List[np.ndarray],
        imgpoints: List[np.ndarray],
        rvecs: Any,
        tvecs: Any,
        K: np.ndarray,
        D: np.ndarray,
    ) -> np.ndarray:
        """Per-view reprojection RMS (px) — ``cv2.fisheye.calibrate`` does not report it."""
        errors = []
        for obj, img, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
            projected, _ = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3), rvec, tvec, K, D)
            diff = projected.reshape(-1, 2) - img.reshape(-1, 2)
            errors.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))))
        return np.array(errors)

    def _log_sanity_checks(self) -> None:
        """Cheap plausibility checks that catch a garbage calibration early."""
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]
        w, h = self.image_size

        ratio = fx / fy
        if abs(ratio - 1.0) > 0.02:
            logging.warning(f"⚠️ fx/fy = {ratio:.4f} — square pixels should give ≈ 1.0; "
                            f"the view set may lack tilt/position diversity")
        else:
            logging.info(f"✅ fx/fy = {ratio:.4f}")

        off_x = abs(cx - w / 2.0) / w
        off_y = abs(cy - h / 2.0) / h
        if max(off_x, off_y) > 0.10:
            logging.warning(f"⚠️ Principal point ({cx:.1f}, {cy:.1f}) is far from the image center "
                            f"({off_x * 100:.1f}% / {off_y * 100:.1f}% offset)")
        else:
            logging.info(f"✅ Principal point offset: {off_x * 100:.1f}% / {off_y * 100:.1f}% of the image")

    def save_calibration_parameters(self, file_path: str) -> bool:
        """Save calibration parameters to a file.

        Args:
            file_path: Path to save calibration parameters

        Returns:
            True if parameters were saved successfully, False otherwise
        """
        if (self.camera_matrix is None) or (self.dist_coeffs is None):
            logging.error(f"❌ No calibration data available")
            return False

        try:
            # Create XML structure
            root = ET.Element("camera_calibration")

            # Add image size
            image_size_elem = ET.SubElement(root, "image_size")
            ET.SubElement(image_size_elem, "width").text = str(self.image_size[0])
            ET.SubElement(image_size_elem, "height").text = str(self.image_size[1])

            # Add camera matrix
            camera_matrix_elem = ET.SubElement(root, "camera_matrix")
            ET.SubElement(camera_matrix_elem, "fx").text = str(self.camera_matrix[0, 0])
            ET.SubElement(camera_matrix_elem, "fy").text = str(self.camera_matrix[1, 1])
            ET.SubElement(camera_matrix_elem, "ppx").text = str(self.camera_matrix[0, 2])
            ET.SubElement(camera_matrix_elem, "ppy").text = str(self.camera_matrix[1, 2])

            # Add distortion coefficients
            dist_coeffs_elem = ET.SubElement(root, "distortion_coefficients")
            dist_coeffs_flat = self.dist_coeffs.flatten()
            for i, coeff in enumerate(dist_coeffs_flat):
                ET.SubElement(dist_coeffs_elem, f"coeff_{i}").text = str(coeff)

            # Add camera model type
            ET.SubElement(root, "camera_model").text = "fisheye" if self.fisheye else "pinhole"
            ET.SubElement(root, "num_distortion_coeffs").text = str(len(dist_coeffs_flat))

            # Add reprojection error
            ET.SubElement(root, "reprojection_error").text = str(self.reprojection_error)

            # Provenance: when and from what the calibration was computed
            ET.SubElement(root, "created").text = datetime.now().isoformat(timespec="seconds")
            if self.kept_view_names:
                views_elem = ET.SubElement(root, "views")
                ET.SubElement(views_elem, "used").text = str(len(self.kept_view_names))
                ET.SubElement(views_elem, "pruned").text = str(len(self.pruned_views))
                if self.per_view_errors is not None and len(self.per_view_errors):
                    ET.SubElement(views_elem, "per_view_error_mean").text = str(float(np.mean(self.per_view_errors)))
                    ET.SubElement(views_elem, "per_view_error_max").text = str(float(np.max(self.per_view_errors)))
            if self.detector is not None:
                board_config = self.detector.board_config
                board_elem = ET.SubElement(root, "board")
                ET.SubElement(board_elem, "x_squares").text = str(board_config.x_squares)
                ET.SubElement(board_elem, "y_squares").text = str(board_config.y_squares)
                ET.SubElement(board_elem, "square_length").text = str(board_config.square_length)
                ET.SubElement(board_elem, "marker_length").text = str(board_config.marker_length)

            # Create directory if it doesn't exist
            dir_path = os.path.dirname(file_path)
            if dir_path:  # Only create directory if path contains a directory
                os.makedirs(dir_path, exist_ok=True)

            # Write to file with proper indentation
            tree = ET.ElementTree(root)

            # Helper function to add indentation
            def indent(elem, level=0):
                i = "\n" + level*"  "
                if len(elem):
                    if not elem.text or not elem.text.strip():
                        elem.text = i + "  "
                    if not elem.tail or not elem.tail.strip():
                        elem.tail = i
                    for elem in elem:
                        indent(elem, level+1)
                    if not elem.tail or not elem.tail.strip():
                        elem.tail = i
                else:
                    if level and (not elem.tail or not elem.tail.strip()):
                        elem.tail = i

            # Apply indentation
            indent(root)

            # Write to file
            tree.write(file_path, encoding="utf-8", xml_declaration=True)

            logging.info(f"✅ Calibration parameters saved to {file_path}")
            return True

        except Exception as e:
            logging.error(f"❌ Error saving calibration parameters: {str(e)}")
            return False

    def save_calibration_json(self, file_path: str) -> bool:
        """Save calibration data samples to a JSON file.

        Args:
            file_path: Path to save the JSON file

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            data = {
                "camera_params": {
                    "camera_name": "cam_0", # Default
                    "model": "fisheye" if self.fisheye else "pinhole",
                    "resolution": {
                        "width": self.image_size[0],
                        "height": self.image_size[1]
                    }
                },
                "board_params": {
                    "rows": int(self.detector.board_config.y_squares),
                    "cols": int(self.detector.board_config.x_squares),
                    "square_size": float(self.detector.board_config.square_length)
                },
                "samples": self.calibration_samples
            }

            # Create directory if it doesn't exist
            dir_path = os.path.dirname(file_path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)

            with open(file_path, 'w') as f:
                json.dump(data, f, indent=4)
            
            logging.info(f"✅ Calibration data saved to {file_path}")
            return True

        except Exception as e:
            logging.error(f"❌ Error saving calibration JSON: {str(e)}")
            return False

    @staticmethod
    def load_calibration_parameters(file_path: str) -> Optional[Dict[str, Any]]:
        """Load calibration parameters from an XML file.

        Args:
            file_path: Path to the saved XML file

        Returns:
            Dict with keys ``camera_matrix``, ``dist_coeffs``, ``image_size``,
            ``fisheye``, ``reprojection_error``, or None on failure
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Camera parameter file not found: {file_path}")
        
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()

            # Image size
            width = int(root.find("image_size/width").text)
            height = int(root.find("image_size/height").text)
            image_size = (width, height)

            # Camera intrinsics
            fx = float(root.find("camera_matrix/fx").text)
            fy = float(root.find("camera_matrix/fy").text)
            ppx = float(root.find("camera_matrix/ppx").text)
            ppy = float(root.find("camera_matrix/ppy").text)

            camera_matrix = np.array([
                [fx,  0, ppx],
                [ 0, fy, ppy],
                [ 0,  0,   1]
            ], dtype=np.float64)

            # Distortion coefficients
            num_coeffs = int(root.find("num_distortion_coeffs").text)
            dist_coeffs = np.zeros((num_coeffs, 1), dtype=np.float64)
            for i in range(num_coeffs):
                coeff_elem = root.find(f"distortion_coefficients/coeff_{i}")
                if coeff_elem is not None:
                    dist_coeffs[i] = float(coeff_elem.text)

            # Camera model
            cam_model_text = root.find("camera_model").text
            fisheye = True if cam_model_text.lower() == "fisheye" else False

            # Reprojection error
            reprojection_error_elem = root.find("reprojection_error")
            reprojection_error = float(reprojection_error_elem.text) if reprojection_error_elem is not None else None

            logging.info(f"✅ Calibration parameters loaded from {file_path}")
            
            return {"camera_matrix": camera_matrix,
                    "dist_coeffs": dist_coeffs,
                    "image_size": image_size,
                    "fisheye": fisheye,
                    "reprojection_error": reprojection_error}

        except Exception as e:
            logging.error(f"❌ Failed to load calibration from {file_path}: {str(e)}")
            return None
    
    def get_calibration_metrics(self) -> Dict[str, Any]:
        """Get calibration metrics.

        Returns:
            Dictionary containing calibration metrics
        """
        if (self.camera_matrix is None) or (self.dist_coeffs is None):
            return {"error": "No calibration data available"}

        metrics = {
            "reprojection_error": self.reprojection_error,
            "image_size": self.image_size,
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.flatten().tolist(),
            "num_images": len(self.all_corners),
            "num_views_used": len(self.kept_view_names),
            "num_views_pruned": len(self.pruned_views),
        }
        if self.per_view_errors is not None and len(self.per_view_errors):
            metrics["per_view_error_mean"] = float(np.mean(self.per_view_errors))
            metrics["per_view_error_max"] = float(np.max(self.per_view_errors))
        return metrics
    
    def show_calibration_metrics(self, metrics: Dict[str, Any]) -> bool:
        """Show calibration metrics.

        args:
            metrics: Dictionary containing calibration metrics

        Returns:
            Treue if metrics were shown successfully, False otherwise
        """
        try:
            logging.info(f"⭐ ───────────── Calibration Quality ───────────── ⭐")
            for key, value in metrics.items():
                if isinstance(value, list):
                    result = f"{key}:\n{np.array(value)}\n"
                else:
                    result = f"{key}: {value}"
                if "error" in key:
                    result = f"{result} ⬅️"
                logging.info(result)
            return True
        
        except Exception as e:
            logging.error(f"❌ Error showing calibration metrics: {str(e)}")
            return False

    def undistort_point(
        self,
        pt: Tuple[float, float],
        new_camera_matrix: np.ndarray,
        R: Optional[np.ndarray] = None
    ) -> Optional[Tuple[int, int]]:
        """Undistort a single image point to rectified pixel coordinates.

        args:
            pt: Distorted pixel in the original fisheye image as (x, y).
            new_camera_matrix: The projection matrix P used for image undistortion.
            R: Optional 3x3 rectification rotation. Defaults to identity.

        Returns:
            Rectified pixel location (u, v) in the undistorted image, or None on failure.
        """
        try:
            if (self.camera_matrix is None) or (self.dist_coeffs is None):
                logging.error("❌ No calibration data available")
                return None

            if R is None:
                R = np.eye(3, dtype=np.float64)

            # Shape must be (N, 1, 2), dtype float64
            distorted_pts = np.array([[[pt[0], pt[1]]]], dtype=np.float64)

            # Map to rectified pixels using the same R and P as used for image undistortion
            rectified_pts = cv2.fisheye.undistortPoints(
                distorted=distorted_pts,
                K=self.camera_matrix,
                D=self.dist_coeffs,
                R=R,
                P=new_camera_matrix
            )

            rect_point = (
                int(round(rectified_pts[0, 0, 0])),
                int(round(rectified_pts[0, 0, 1]))
            )

            logging.debug(f"🔎 Undistorted point {pt} → {rect_point}")
            return rect_point

        except Exception as e:
            logging.error(f"❌ Error undistorting point: {str(e)}")
            return None

    def undistort_image(
        self, image: np.ndarray, balance: float = 1.0, simple: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Undistort an image using calibration parameters.

        Args:
            image: Input image
            balance: Balance value for undistortion (0.0 = crop, 1.0 = stretch)
            simple: Whether to use simple undistortion (no remapping)

        Returns:
            Tuple of (undistorted image, new camera matrix); with no calibration
            data available, returns (input image, None)
        """
        if (self.camera_matrix is None) or (self.dist_coeffs is None):
            logging.error(f"❌ No calibration data available")
            return image, None

        R = np.eye(3)
        m1type = cv2.CV_16SC2
        h, w = image.shape[:2]
        img_size = (w, h)

        if self.fisheye:
            # Fisheye undistortion
            # Get optimal new camera matrix for fisheye
            new_camera_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K=self.camera_matrix,
                D=self.dist_coeffs,
                image_size=img_size,
                R=R,
                balance=balance
            )

            # Create undistortion maps
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                K=self.camera_matrix,
                D=self.dist_coeffs,
                R=R,
                P=new_camera_matrix,
                size=img_size,
                m1type=m1type
            )

            # Apply undistortion
            undistorted = cv2.remap(
                src=image,
                map1=map1,
                map2=map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT
            )

        else:
            # Pinhole undistortion
            # Get optimal new camera matrix
            new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
                cameraMatrix=self.camera_matrix,
                distCoeffs=self.dist_coeffs,
                imageSize=img_size,
                alpha=balance,
                newImgSize=img_size
            )

            if simple:
                # Undistort
                undistorted = cv2.undistort(
                    src=image,
                    cameraMatrix=self.camera_matrix,
                    distCoeffs=self.dist_coeffs,
                    dst=None,
                    newCameraMatrix=new_camera_matrix
                )

                # Crop the image
                x, y, w, h = roi
                if w > 0 and h > 0:
                    undistorted = undistorted[y:y+h, x:x+w]
            else:
                
                # Create undistortion maps
                map1, map2 = cv2.initUndistortRectifyMap(
                    cameraMatrix=self.camera_matrix,
                    distCoeffs=self.dist_coeffs,
                    R=R,
                    newCameraMatrix=new_camera_matrix,
                    size=img_size,
                    m1type=m1type
                )
            
                # Apply undistortion
                undistorted = cv2.remap(
                    src=image,
                    map1=map1,
                    map2=map2,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT
                )
        return undistorted, new_camera_matrix
