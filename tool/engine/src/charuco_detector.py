"""Charuco board detection and visualization module.

This module provides a class for detecting Charuco boards in images and videos,
as well as visualizing the results.
"""
# === Standard Libraries ===
import os
import logging
import argparse
from typing import *

# === Third-Party Libraries ===
import cv2
import numpy as np

# === Local Modules ===
from src.calibration import CameraCalibrator, WIDE_FOV_MAX_THETA_DEG
from configs.config import Resolution, CharucoBoardConfig, DetectorConfig, CharucoDetectorConfig


class CharucoDetector:
    """Class for detecting and visualizing Charuco boards.

    This class encapsulates the functionality for detecting Charuco boards
    in images and videos, as well as visualizing the results.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        board_config: CharucoBoardConfig,
        detector_config: DetectorConfig,
        charuco_detector_config: CharucoDetectorConfig,
    ):
        """Initialize the CharucoDetector.

        Args:
            args: Command-line arguments
            board_config: Configuration for the Charuco board
            detector_config: Configuration for the Aruco detector
            charuco_detector_config: Configuration for the Charuco detector
        """       
        self.args = args
        self.board_config = board_config
        self.detector_config = detector_config
        self.charuco_detector_config = charuco_detector_config

        # Create detector parameters
        self.detector_params = detector_config.create_detector_params()
        self.charuco_params = charuco_detector_config.create_charuco_params()

        # Create the Charuco detector
        self.detector = cv2.aruco.CharucoDetector(
            board=board_config.board,
            detectorParams=self.detector_params,
            charucoParams=self.charuco_params
        )
        
        # Prepare object points (3D points in real-world space)
        self.obj_names = {"inner-corners": -1, "squares": 0, "all-corners": 1}
        self.objpoints = {"inner-corners": None, "squares": None, "all-corners": None, "temp": None}
        for key, value in self.obj_names.items():
            x_squares = board_config.x_squares + value
            y_squares = board_config.y_squares + value
            
            objp = np.zeros((x_squares * y_squares, 3), np.float64)
            objp[:, :2] = np.mgrid[0:x_squares, 0:y_squares].T.reshape(-1, 2)
            objp *= board_config.square_length  # Scale according to real square size
            self.objpoints[key] = objp.astype(np.float64).reshape(-1, 1, 3)

        # Camera parameters
        self.camera_matrix = None
        self.dist_coeffs = None
        self.image_size = None
        self.fisheye = None
        self.reprojection_error = None
        
        self.rvec_obj_in_dst_cam = None
        self.tvec_obj_in_dst_cam = None
        
        # Load camera parameters if provided
        self.set_camera_params()
    
    def set_temp_objpoints(self, charuco_ids: np.ndarray):
        """Set temporary object points for current board.

        Args:
            charuco_ids: IDs of detected Charuco corners
        """
        # No board detected this frame -> nothing to select. Clear any stale
        # temp points and skip (this is normal for a live feed, not an error).
        if charuco_ids is None or len(charuco_ids) == 0:
            self.objpoints["temp"] = None
            return

        try:
            self.objpoints["temp"] = self.objpoints["inner-corners"][charuco_ids.flatten()]

        except Exception as e:
            logging.error(f"❌ Error during setting temporary object points: {str(e)}")
    
    def set_camera_params(self) -> None:
        """Set camera intrinsic parameters."""
        try:
            # Load camera parameters (modes such as 'collect'/'filter' don't define --camera-params)
            camera_params = getattr(self.args, "camera_params", None)
            if camera_params is None:
                # Create synthetic camera parameters if not available. Only live-camera modes
                # (detect/collect/GUI) have a resolution and need them for pose overlays;
                # offline modes such as 'calibrate'/'filter' take the size from the images.
                if (self.camera_matrix is None) and (self.dist_coeffs is None) and hasattr(self.args, "resolution"):
                    self.set_synthetic_camera_params(fov_deg=60)
            else:
                params = CameraCalibrator.load_calibration_parameters(camera_params)
                
                self.camera_matrix = params["camera_matrix"]
                self.dist_coeffs = params["dist_coeffs"]
                self.image_size = params["image_size"]
                self.fisheye = params["fisheye"]
                self.reprojection_error = params["reprojection_error"]
                
        except Exception as e:
            logging.error(f"❌ Error loading camera parameters: {str(e)}")
    
    def reset_camera_params(self, new_image_size, new_camera_matrix) -> None:
        """Set camera intrinsic parameters.

        Args:
            new_image_size: New image size
            new_camera_matrix: New camera matrix
        """
        self.camera_matrix = new_camera_matrix
        self.dist_coeffs = np.zeros((1, 4))
        self.image_size = new_image_size
        self.fisheye = False
        self.reprojection_error = None
        
    def set_synthetic_camera_params(self, resolution: np.ndarray = None, fov_deg: float = None) -> None:
        """Set synthetic camera intrinsic parameters.

        Args:
            resolution: Image resolution (width, height)
            fov_deg: Field of view of the camera in degrees (default: None)
        """
        try:
            if resolution is not None:
                width = resolution[0]
                height = resolution[1]
            else:
                width, height = getattr(Resolution, getattr(self.args, "resolution", "OMS"))
                
            # Principal point at the center of the image
            cx = width / 2
            cy = height / 2
            
            # Calculate focal length from FOV
            if fov_deg is not None:
                fov_rad = np.deg2rad(fov_deg)
                fx = fy = width / (2 * np.tan(fov_rad / 2)) # ≈ 1662.0
            else:
                fx = fy = 1000.0    # Arbitrary focal length in pixels (you define it)

            # Set camera matrix and distortion coefficients
            self.camera_matrix = np.array([
                [fx,  0, cx],
                [0,  fy, cy],
                [0,   0,  1]
            ], dtype=np.float64)
            self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)
            
            logging.info(f"✅ Synthetic camera parameters set for resolution {width}x{height}.")
        except Exception as e:
            logging.error(f"❌ Error setting synthetic camera parameters: {str(e)}")

    def detect_board(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray],
                                                       Optional[np.ndarray],
                                                       Optional[List[np.ndarray]],
                                                       Optional[np.ndarray]]:
        """Detect Charuco board in a frame.

        Args:
            frame: Input frame (BGR or grayscale)

        Returns:
            Tuple containing:
                - charuco_corners: Detected Charuco corners
                - charuco_ids: IDs of detected Charuco corners
                - marker_corners: Detected marker corners
                - marker_ids: IDs of detected markers
        """
        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        # Detect markers and interpolate Charuco corners
        try:
            charuco_corners, charuco_ids, marker_corners, marker_ids = self.detector.detectBoard(gray)
            return charuco_corners, charuco_ids, marker_corners, marker_ids
        except Exception as e:
            logging.error(f"❌ Error detecting Charuco board: {str(e)}")
            return None, None, None, None

    def draw_detected_markers_cv2(self,
                                  frame: np.ndarray,
                                  marker_corners: List[np.ndarray],
                                  marker_ids: np.ndarray,
                                  color: Tuple[int, int, int] = (0, 255, 255)) -> None:
        """Draw detected markers on the frame.

        Args:
            frame: Input frame to draw on
            marker_corners: Detected marker corners
            marker_ids: IDs of detected markers
            color: Color to draw markers (BGR)
        """
        if marker_corners and len(marker_corners) > 0:
            cv2.aruco.drawDetectedMarkers(frame, marker_corners, marker_ids, borderColor=color)

    def draw_detected_corners_cv2(self,
                                  frame: np.ndarray,
                                  charuco_corners: np.ndarray,
                                  charuco_ids: np.ndarray,
                                  color: Tuple[int, int, int] = (255, 255, 0)) -> None:
        """Draw detected Charuco inner-corners on the frame.

        Args:
            frame: Input frame to draw on
            charuco_corners: Detected Charuco corners
            charuco_ids: IDs of detected Charuco corners
            color: Color to draw corners (BGR)
        """
        if (charuco_corners is not None) and (len(charuco_corners) > 0):
            cv2.aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids, cornerColor=color)

    @staticmethod
    def _put_edged_text(frame: np.ndarray,
                        text: str,
                        org: Tuple[int, int],
                        font_scale: float,
                        color: Tuple[int, int, int],
                        thickness: int,
                        edge_color: Tuple[int, int, int] = (0, 0, 0)) -> None:
        """Draw text with a black outline so ids stay readable over any background.

        Args:
            frame: Input frame to draw on
            text: Text to render
            org: Bottom-left corner of the text
            font_scale: Font scale
            color: Fill color of the glyphs (BGR)
            thickness: Fill thickness
            edge_color: Outline color (BGR)
        """
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    edge_color, thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    color, thickness, cv2.LINE_AA)

    def draw_detected_corners(self,
                              frame: np.ndarray,
                              charuco_corners: np.ndarray,
                              charuco_ids: np.ndarray,
                              font_scale: float = 0.7,
                              font_color: Tuple[int, int, int] = (0, 0, 255),
                              thickness: int = 2,
                              point_color: Tuple[int, int, int] = (0, 255, 0),
                              point_radius: int = 5,
                              edge_color: Tuple[int, int, int] = (0, 0, 0),
                              edge_thickness: int = 2) -> None:
        """Draw inner Charuco corners as filled dots with a black edge and their id.

        Matches the look of ``visualize_corners.py``: a bright filled dot ringed in
        black (so it reads clearly over any background) with the corner id beside it.

        Args:
            frame: Input frame to draw on
            charuco_corners: Detected Charuco corners
            charuco_ids: IDs of detected Charuco corners
            font_scale: Font scale for the id text
            font_color: Id text color (BGR)
            thickness: Id text thickness
            point_color: Fill color of the corner dot (BGR)
            point_radius: Corner dot radius in pixels
            edge_color: Color of the dot's outline ring (BGR)
            edge_thickness: Thickness of the outline ring
        """
        if (charuco_corners is not None) and (charuco_ids is not None):
            for corner, corner_id in zip(charuco_corners, charuco_ids.flatten()):
                org = (int(corner[0][0]), int(corner[0][1]))
                cv2.circle(frame, org, point_radius, point_color, -1)           # filled dot
                cv2.circle(frame, org, point_radius, edge_color, edge_thickness)  # black edge
                self._put_edged_text(frame,
                                     str(corner_id),
                                     (org[0] + point_radius + 2, org[1] - point_radius - 2),
                                     font_scale,
                                     font_color,
                                     thickness)

    def draw_detected_markers_pretty(self,
                                     frame: np.ndarray,
                                     marker_corners: List[np.ndarray],
                                     marker_ids: np.ndarray,
                                     color: Tuple[int, int, int] = (0, 165, 255),
                                     edge_color: Tuple[int, int, int] = (0, 0, 0),
                                     thickness: int = 2) -> None:
        """Draw detected ArUco markers as amber quads with black-edged corner dots.

        Deliberately a different color from the green inner-corner dots so markers
        (amber squares) and inner corners (green dots) are easy to tell apart.

        Args:
            frame: Input frame to draw on
            marker_corners: Detected marker corners (list of (1, 4, 2) arrays)
            marker_ids: IDs of detected markers
            color: Quad / dot / id color (BGR)
            edge_color: Color of each corner dot's outline ring (BGR)
            thickness: Quad outline thickness
        """
        if not marker_corners:
            return

        ids = marker_ids.flatten() if marker_ids is not None else [None] * len(marker_corners)
        for quad, marker_id in zip(marker_corners, ids):
            pts = quad.reshape(-1, 2).astype(np.int32)
            cv2.polylines(frame, [pts], True, color, thickness, cv2.LINE_AA)
            for p in pts:
                cv2.circle(frame, (int(p[0]), int(p[1])), 4, color, -1)
                cv2.circle(frame, (int(p[0]), int(p[1])), 4, edge_color, 1)
            if marker_id is not None:
                center = pts.mean(axis=0).astype(int)
                self._put_edged_text(frame,
                                     str(marker_id),
                                     (center[0] - 6, center[1] + 6),
                                     0.6,
                                     color,
                                     2)

    def _pose_inputs(self, charuco_corners: np.ndarray,
                     charuco_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Corners, K, D and a keep-mask to feed a pinhole pose solver.

        A fisheye model has no pinhole equivalent, so its corners are undistorted to
        normalized coordinates and solved with K = I and no distortion. Corners more than
        WIDE_FOV_MAX_THETA_DEG off-axis (>180 deg lenses) cannot be put on that plane and
        are left out, like in ``--wide-fov`` calibration. If the kept corners lie on one
        board row/column (common at a fisheye edge) the pose is undefined: keep is all False.
        """
        keep = np.ones(len(charuco_corners), bool)
        if self.fisheye:
            radius = np.linalg.norm(charuco_corners.reshape(-1, 2) - self.camera_matrix[:2, 2], axis=1)
            keep = radius <= self.camera_matrix[0, 0] * np.radians(WIDE_FOV_MAX_THETA_DEG)

        board_xy = self.objpoints["inner-corners"][charuco_ids.flatten()[keep]].reshape(-1, 3)[:, :2]
        spread = np.linalg.svd(board_xy - board_xy.mean(axis=0), compute_uv=False) if len(board_xy) >= 2 else [0, 0]
        if spread[1] < 1e-3 * spread[0] or spread[0] == 0:
            keep[:] = False

        if self.fisheye:
            corners = charuco_corners.reshape(-1, 1, 2).astype(np.float64)[keep]
            normalized = cv2.fisheye.undistortPoints(corners, self.camera_matrix, self.dist_coeffs) if keep.any() else corners
            return normalized, np.eye(3), np.zeros((4, 1)), keep
        return charuco_corners[keep], self.camera_matrix, self.dist_coeffs, keep

    def _project(self, points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        """Project 3D board points into the (raw) image with the loaded camera model."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 3)
        if self.fisheye:
            projected, _ = cv2.fisheye.projectPoints(points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
        else:
            projected, _ = cv2.projectPoints(points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
        return projected.reshape(-1, 2)

    def estimate_pose_CharucoBoard(self,
                                   charuco_corners: np.ndarray,
                                   charuco_ids: np.ndarray
                                   ) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """Estimate pose of the Charuco board.

        Args:
            charuco_corners: Detected Charuco corners
            charuco_ids: IDs of detected Charuco corners

        Returns:
            Tuple containing:
                - success: True if pose estimation was successful
                - rvec: Rotation vector (None if estimation failed)
                - tvec: Translation vector (None if estimation failed)
        """
        if (
            (self.camera_matrix is None) or
            (self.dist_coeffs is None) or
            (charuco_corners is None) or
            (charuco_ids is None) or
            (len(charuco_corners) < 4)
        ):
            return False, None, None

        try:
            corners, camera_matrix, dist_coeffs, keep = self._pose_inputs(charuco_corners, charuco_ids)
            if keep.sum() < 6:  # its internal DLT needs >= 6 points
                return False, None, None
            success, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
                corners.astype(np.float32),
                charuco_ids[keep],
                self.board_config.board,
                camera_matrix,
                dist_coeffs,
                None,
                None
            )

            if success:
                rvec = np.array(rvec, dtype=np.float64)
                tvec = np.array(tvec, dtype=np.float64)
                return True, rvec, tvec
            else:
                return False, None, None
        except Exception as e:
            logging.error(f"❌ Error estimating pose: {str(e)}")
            return False, None, None

    def estimate_pose_solvePnP(self,
                               charuco_corners: np.ndarray,
                               charuco_ids: np.ndarray
                               ) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """Estimate pose of the Charuco board.

        Args:
            charuco_corners: Detected Charuco corners
            charuco_ids: IDs of detected Charuco corners

        Returns:
            Tuple containing:
                - success: True if pose estimation was successful
                - rvec: Rotation vector (None if estimation failed)
                - tvec: Translation vector (None if estimation failed)
        """
        if (
            (self.camera_matrix is None) or
            (self.dist_coeffs is None) or
            (charuco_corners is None) or
            (charuco_ids is None) or
            (len(charuco_corners) < 6)  # solvePnP's DLT needs >= 6 points
        ):
            return False, None, None

        try:
            corners, camera_matrix, dist_coeffs, keep = self._pose_inputs(charuco_corners, charuco_ids)
            if keep.sum() < 6:
                return False, None, None
            success, rvec, tvec = cv2.solvePnP(
                self.objpoints["temp"][keep],
                corners,
                camera_matrix,
                dist_coeffs,
                None,
                None,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                rvec = np.array(rvec, dtype=np.float64)
                tvec = np.array(tvec, dtype=np.float64)
                return True, rvec, tvec
            else:
                return False, None, None
        except Exception as e:
            logging.error(f"❌ Error estimating pose: {str(e)}")
            return False, None, None
    
    def draw_board_pose(self,
                        frame: np.ndarray,
                        rvec: np.ndarray,
                        tvec: np.ndarray,
                        axis_length: float = 0.1,
                        thickness: int = 4,
                        edge_thickness: int = 3) -> None:
        """Draw the board-pose axes as black-edged colored lines with a white origin.

        Like ``cv2.drawFrameAxes`` but every axis is outlined in black and the origin
        is marked with a big white dot (black ring), so the pose reads clearly over
        any background.

        Args:
            frame: Input frame to draw on
            rvec: Rotation vector
            tvec: Translation vector
            axis_length: Length of the axes, in the same units as ``tvec``
            thickness: Colored axis-line thickness
            edge_thickness: Black outline width added on each side of a line
        """
        axis = np.float32([[0, 0, 0],
                           [axis_length, 0, 0],
                           [0, axis_length, 0],
                           [0, 0, axis_length]]).reshape(-1, 3)
        pts = self._project(axis, rvec, tvec).astype(int)
        origin = tuple(pts[0])
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # X=red, Y=green, Z=blue (BGR)

        # Black outlines first, then the colored axes on top, so the colors stay
        # unbroken where the three axes meet at the origin.
        for tip in pts[1:]:
            cv2.line(frame, origin, tuple(tip), (0, 0, 0), thickness + 2 * edge_thickness, cv2.LINE_AA)
        for tip, color in zip(pts[1:], colors):
            cv2.line(frame, origin, tuple(tip), color, thickness, cv2.LINE_AA)

        # Big white origin dot with a black edge (the pose "starting point")
        cv2.circle(frame, origin, 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, origin, 9, (0, 0, 0), 2, cv2.LINE_AA)

    def project_points(self,
                       frame: np.ndarray,
                       rvec: np.ndarray,
                       tvec: np.ndarray,
                       objpoints_type: str = "inner-corners",
                       color: Tuple[int, int, int] = (0, 0, 255),
                       radius: int = 5
                       ) -> None:
        """Project 3D points to image plane.

        Args:
            frame: Input frame to draw on
            rvec: Rotation vector
            tvec: Translation vector
            objpoints_type: Type of object points to project
            color: Color to draw points (BGR)
            radius: Radius of points to draw
        """
        proj_points = self._project(self.objpoints[objpoints_type], rvec, tvec)
        
        # Draw projected points
        for p in proj_points:
            cv2.circle(frame, (int(p[0]), int(p[1])), radius, color, -1)

    def generate_board_image(self,
                             pixels_per_square: int = 300,
                             margin_percent: float = 0.05,
                             border_bits: int = 1) -> np.ndarray:
        """Generate an image of the Charuco board.

        Args:
            pixels_per_square: Number of pixels per square
            margin_percent: Margin around the board as a percentage (0.05 = 5%) of the minimum grid dimension
            border_bits: Width of marker borders

        Returns:
            Image of the Charuco board
        """
        # Calculate grid size
        width_grid = self.board_config.x_squares * pixels_per_square
        height_grid = self.board_config.y_squares * pixels_per_square

        # Calculate margin size in pixels based on percentage
        margin_size = int(margin_percent * min(width_grid, height_grid))

        # Calculate image size
        width = width_grid + (2 * margin_size)
        height = height_grid + (2 * margin_size)

        # Generate board image
        board_img = self.board_config.board.generateImage(
            outSize=(width, height),
            marginSize=margin_size,
            borderBits=border_bits)
        return board_img

    def save_board_image(self,
                         output_path: str,
                         pixels_per_square: int = 300,
                         margin_percent: float = 0.05,
                         border_bits: int = 1) -> bool:
        """Generate and save an image of the Charuco board.

        Args:
            output_path: Path to save the board image
            pixels_per_square: Number of pixels per square
            margin_percent: Margin around the board as a percentage (0.05 = 5%) of the minimum grid dimension
            border_bits: Width of marker borders

        Returns:
            True if the image was saved successfully, False otherwise
        """
        try:
            # Generate board image
            board_img = self.generate_board_image(pixels_per_square, margin_percent, border_bits)

            # Create directory if it doesn't exist
            dir_path = os.path.dirname(output_path)
            if dir_path:  # Only create directory if path contains a directory
                os.makedirs(dir_path, exist_ok=True)
                
            # Save image
            cv2.imwrite(output_path, board_img)
            logging.info(f"✅ Saved Charuco board image to {output_path}")
            return True
        except Exception as e:
            logging.error(f"❌ Error saving board image: {str(e)}")
            return False

    def run_charuco_pipeline(self, frame: np.ndarray, detection: Optional[tuple] = None) -> np.ndarray:
        """Process a single frame to detect and visualize Charuco board.

        Args:
            frame: Input frame to process
            detection: Result of :meth:`detect_board` for this frame, if already known
        """
        # Fisheye intrinsics work on the raw frame: pose from undistorted points,
        # overlays via cv2.fisheye.projectPoints (see _pose_inputs / _project).

        # Detect Charuco board
        charuco_corners, charuco_ids, marker_corners, marker_ids = detection or self.detect_board(frame)
        
        # Visualization
        if self.args.draw_charuco_markers_cv2:
            self.draw_detected_markers_cv2(frame, marker_corners, marker_ids)

        if self.args.draw_charuco_corners_cv2:
            self.draw_detected_corners_cv2(frame, charuco_corners, charuco_ids)

        # Set temporary object points
        self.set_temp_objpoints(charuco_ids)
        # =======================================================

        # Estimate pose if camera parameters are available
        if self.args.use_estimate_pose_charuco_board:
            objpoints_type = "all-corners"
            success, rvec, tvec = self.estimate_pose_CharucoBoard(charuco_corners, charuco_ids)
        else:
            objpoints_type = "temp"
            success, rvec, tvec = self.estimate_pose_solvePnP(charuco_corners, charuco_ids)

        if success:
            # Draw axes
            if self.args.draw_board_pose_cv2:
                self.draw_board_pose(frame, rvec, tvec, axis_length=0.2)

            # Project 3D points to image plane
            if self.args.project_points:
                self.project_points(frame, rvec, tvec, objpoints_type=objpoints_type)
        
        # Pretty overlay: amber markers + green black-edged corner dots (+ ids)
        if self.args.draw_charuco_corners:
            self.draw_detected_markers_pretty(frame, marker_corners, marker_ids)
            self.draw_detected_corners(frame, charuco_corners, charuco_ids)
        
        return frame

    def transform_object_pose_between_cameras(
        self,
        rvec_obj_in_src_cam: np.ndarray,
        tvec_obj_in_src_cam: np.ndarray,
        src_cam_extrinsic: np.ndarray,
        dst_cam_extrinsic: np.ndarray,
        verbose: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Transform a 3D object's pose from the source camera's coordinate system 
        to the target (destination) camera's coordinate system.

        Parameters:
        ----------
        rvec_obj_in_src_cam : (3, 1) rotation vector of the object in source camera coordinates
        tvec_obj_in_src_cam : (3, 1) translation vector of the object in source camera coordinates
        src_cam_extrinsic : (4, 4) extrinsic matrix of the source camera in world coordinates
        dst_cam_extrinsic : (4, 4) extrinsic matrix of the target camera in world coordinates
        verbose : bool
            If True, prints intermediate transformation matrices

        Returns:
        -------
        rvec_obj_in_dst_cam : (3, 1) rotation vector of the object in destination camera coordinates
        tvec_obj_in_dst_cam : (3, 1) translation vector of the object in destination camera coordinates
        """

        # Convert object rotation vector to rotation matrix
        R_obj_in_src_cam = cv2.Rodrigues(rvec_obj_in_src_cam)[0]

        # Construct the 4x4 pose matrix (homogeneous) of the object in source camera frame
        T_obj_in_src_cam = np.eye(4)
        T_obj_in_src_cam[:3, :3] = R_obj_in_src_cam
        T_obj_in_src_cam[:3, 3] = tvec_obj_in_src_cam.flatten()

        # Compute the transformation from source camera to destination camera
        T_from_src_to_dst = np.linalg.inv(dst_cam_extrinsic) @ src_cam_extrinsic

        # Apply the transformation to move the object's pose into destination camera coordinates
        T_obj_in_dst_cam = T_from_src_to_dst @ T_obj_in_src_cam

        # Extract rotation and translation from the transformed pose
        R_obj_in_dst_cam = T_obj_in_dst_cam[:3, :3]
        rvec_obj_in_dst_cam = cv2.Rodrigues(R_obj_in_dst_cam)[0]
        tvec_obj_in_dst_cam = T_obj_in_dst_cam[:3, 3].reshape(3, 1)

        if verbose:
            print("T_src_to_dst:\n", T_from_src_to_dst)
            print("T_obj_in_dst_cam:\n", T_obj_in_dst_cam)
            print("rvec_obj_in_dst_cam:\n", rvec_obj_in_dst_cam)
            print("tvec_obj_in_dst_cam:\n", tvec_obj_in_dst_cam)
            
        return rvec_obj_in_dst_cam, tvec_obj_in_dst_cam

    def run_charuco_pipeline_extrinsics(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame to detect and visualize Charuco board.

        Args:
            frame: Input frame to process
        """
        E_cam_0 = np.array([
            1., 0., 0., 0.,
            0., 1., 0., 0.,
            0., 0., 1., 0.,
            0., 0., 0., 1.
        ]).reshape(4, 4)
        
        E_cam_4 = np.array([
            0.96312761650608569, -0.058183508893373093, -0.26267827016363859, 624.30689259158066,
            -0.1678050222570607, 0.63325269895843173, -0.75553457483239594, 772.39078599377149,
            0.21030137619286779, 0.77175494721751969, 0.60013967758903364, 356.67495738282247,
            0., 0., 0., 1.
        ]).reshape(4, 4)

        # Undistort image if fisheye model is used
        if self.fisheye:
            calibrator = CameraCalibrator(self, fisheye=self.fisheye)
            calibrator.camera_matrix = self.camera_matrix
            calibrator.dist_coeffs = self.dist_coeffs
            frame, new_camera_matrix = calibrator.undistort_image(frame, 0.0)
            new_image_size = frame.shape[:2][::-1]
            
            # Reset camera parameters
            self.reset_camera_params(new_image_size, new_camera_matrix)
        
        # Detect Charuco board
        charuco_corners, charuco_ids, marker_corners, marker_ids = self.detect_board(frame)
        
        # Visualization
        if self.args.draw_charuco_markers_cv2:
            self.draw_detected_markers_cv2(frame, marker_corners, marker_ids)

        if self.args.draw_charuco_corners_cv2:
            self.draw_detected_corners_cv2(frame, charuco_corners, charuco_ids)

        # Set temporary object points
        self.set_temp_objpoints(charuco_ids)
        # =======================================================

        # Estimate pose if camera parameters are available
        if self.args.use_estimate_pose_charuco_board:
            objpoints_type = "all-corners"
            success, rvec, tvec = self.estimate_pose_CharucoBoard(charuco_corners, charuco_ids)
        else:
            objpoints_type = "temp"
            success, rvec, tvec = self.estimate_pose_solvePnP(charuco_corners, charuco_ids)

        # Estimate pose if camera parameters are available
        if self.rvec_obj_in_dst_cam is None and self.tvec_obj_in_dst_cam is None:
            if self.args.use_estimate_pose_charuco_board:
                objpoints_type = "all-corners"
                success, rvec, tvec = self.estimate_pose_CharucoBoard(charuco_corners, charuco_ids)
            else:
                objpoints_type = "temp"
                success, rvec, tvec = self.estimate_pose_solvePnP(charuco_corners, charuco_ids)
            
            self.rvec_obj_in_dst_cam, self.tvec_obj_in_dst_cam = self.transform_object_pose_between_cameras(
                rvec_obj_in_src_cam=rvec,
                tvec_obj_in_src_cam=tvec,
                src_cam_extrinsic=E_cam_4,
                dst_cam_extrinsic=E_cam_0,
                verbose=False,
            )
        else:
            success = True
            rvec = self.rvec_obj_in_dst_cam
            tvec = self.tvec_obj_in_dst_cam
            objpoints_type = "all-corners" if self.args.use_estimate_pose_charuco_board else "temp"

        if success:
            # Draw axes
            if self.args.draw_board_pose_cv2:
                self.draw_board_pose(frame, rvec, tvec, axis_length=300)

            # Project 3D points to image plane
            if self.args.project_points:
                self.project_points(frame, rvec, tvec, objpoints_type=objpoints_type)
        
        # Pretty overlay: amber markers + green black-edged corner dots (+ ids)
        if self.args.draw_charuco_corners:
            self.draw_detected_markers_pretty(frame, marker_corners, marker_ids)
            self.draw_detected_corners(frame, charuco_corners, charuco_ids)
        
        return frame
