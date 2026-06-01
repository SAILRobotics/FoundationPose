#!/usr/bin/env python3
"""SAM2 mask tracking + FoundationPose 6-DoF estimation from a RealSense D405.

Displays:
  OpenCV window  – live RGB with SAM2 mask overlay + HUD
  Open3D window  – colored point cloud + oriented 3D bounding box at the pose

Prompting UI (on startup and after 'r'):
  left-click   add positive point  (default mode)
  t            toggle positive / negative mode
  u            undo last point
  ENTER/SPACE  confirm and start tracking
  q            abort

Live tracking controls:
  q            quit
  r            re-prompt (resets SAM2 + re-registers pose from scratch)
  s            save snapshot
  space        pause / resume
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:
    import open3d as o3d
except ImportError as exc:
    raise ImportError("open3d is required:  pip install open3d") from exc

try:
    import imageio.v2 as imageio
except ImportError:
    import imageio  # type: ignore

from estimater import *  # noqa: F403  — FoundationPose, ScorePredictor, trimesh, dr, …

MASK_COLOR = (0, 220, 0)
POS_COLOR  = (0, 255, 0)
NEG_COLOR  = (60, 60, 255)


# ── Mesh ─────────────────────────────────────────────────────────────────────

def load_mesh(mesh_file: str) -> trimesh.Trimesh:
    loaded = trimesh.load(mesh_file, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    mesh = loaded.copy()
    white = np.array([245, 245, 245, 255], dtype=np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh, vertex_colors=np.tile(white, (len(mesh.vertices), 1))
    )
    mesh.vertices = mesh.vertices.astype(np.float32)
    return mesh


# ── Camera ────────────────────────────────────────────────────────────────────

class RealSenseD405:
    def __init__(self, serial: str, width: int, height: int, fps: int):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ImportError("pyrealsense2 is required.") from exc

        self.rs = rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

        profile = self.pipeline.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_profile.get_intrinsics()
        self.K = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        logging.info(f"RealSense K:\n{self.K}")

    def warmup(self, n: int):
        for _ in range(n):
            self.pipeline.wait_for_frames()

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        frames = self.align.process(self.pipeline.wait_for_frames())
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise RuntimeError("Failed to read aligned frames from RealSense.")
        bgr = np.asanyarray(color_frame.get_data())
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
        return rgb, depth

    def stop(self):
        self.pipeline.stop()


# ── SAM2 video tracker ────────────────────────────────────────────────────────

@dataclass
class SAM2Prompt:
    positive: list[tuple[int, int]] = field(default_factory=list)
    negative: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class SAM2ObjectState:
    prompt: SAM2Prompt
    mask: np.ndarray
    score: float = 0.0


class SAM2VideoTracker:
    """Online object tracker backed by SAM2VideoPredictor.

    SAM2VideoPredictor maintains a per-frame appearance memory bank, which
    prevents the mask from jumping to visually similar nearby objects.
    Each new frame's tensor is appended directly to inference_state["images"]
    and propagate_in_video is called for that single index so the memory bank
    accumulates correctly without requiring all frames on disk.
    """

    def __init__(self, sam2_root: Path, config: str, checkpoint: str, device: str, buffer_px: int):
        sam2_root = sam2_root.resolve()
        if str(sam2_root) not in sys.path:
            sys.path.insert(0, str(sam2_root))

        try:
            import torch
            import torchvision.transforms.functional as TF
            from PIL import Image as PILImage
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as exc:
            raise ImportError(
                f"SAM2 not found under {sam2_root}. "
                "Check --sam2_root and that sam2 is installed."
            ) from exc

        self.torch = torch
        self.TF = TF
        self.PILImage = PILImage
        self.device = device
        self.buffer_px = buffer_px
        self.predictor = build_sam2_video_predictor(config, checkpoint, device=device)

        self._preview_tmpdir: str | None = None
        self._preview_state: dict | None = None
        self._track_tmpdir: str | None = None
        self._track_state: dict | None = None

        logging.info(f"SAM2 video predictor loaded: {Path(checkpoint).name}  device={device}")

    def _dilate(self, mask: np.ndarray) -> np.ndarray:
        if self.buffer_px <= 0:
            return mask.astype(np.uint8)
        k = 2 * self.buffer_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)

    def _preprocess_rgb(self, rgb: np.ndarray):
        img_size = self.predictor.image_size
        pil = self.PILImage.fromarray(rgb).resize((img_size, img_size), self.PILImage.BILINEAR)
        t = self.TF.to_tensor(pil).cpu()
        cpu = self.torch.device("cpu")
        mean = self.torch.tensor([0.485, 0.456, 0.406], dtype=self.torch.float32, device=cpu)[:, None, None]
        std  = self.torch.tensor([0.229, 0.224, 0.225], dtype=self.torch.float32, device=cpu)[:, None, None]
        return (t - mean) / std

    def _write_jpg(self, tmpdir: str, frame_idx: int, rgb: np.ndarray) -> str:
        path = os.path.join(tmpdir, f"{frame_idx:06d}.jpg")
        cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path

    def _mask_from_logits(self, logits) -> np.ndarray:
        return (logits[0][0] > 0.0).cpu().numpy().astype(np.uint8)

    def _score_from_logits(self, logits) -> float:
        return float(logits[0][0].sigmoid().mean().item())

    def _add_prompts(self, state: dict, prompt: SAM2Prompt, frame_idx: int = 0):
        points = np.array(prompt.positive + prompt.negative, dtype=np.float32)
        labels = np.array([1] * len(prompt.positive) + [0] * len(prompt.negative), dtype=np.int32)
        with self.torch.inference_mode():
            _, _, logits = self.predictor.add_new_points_or_box(
                inference_state=state, frame_idx=frame_idx, obj_id=1,
                points=points, labels=labels,
            )
        return self._dilate(self._mask_from_logits(logits)), self._score_from_logits(logits)

    # ── Prompting-UI support ──────────────────────────────────────────────────

    def set_preview_image(self, rgb: np.ndarray):
        if self._preview_tmpdir:
            shutil.rmtree(self._preview_tmpdir, ignore_errors=True)
        self._preview_tmpdir = tempfile.mkdtemp()
        self._write_jpg(self._preview_tmpdir, 0, rgb)
        with self.torch.inference_mode():
            self._preview_state = self.predictor.init_state(self._preview_tmpdir)

    def preview_prompt(self, prompt: SAM2Prompt) -> tuple[np.ndarray | None, float]:
        if self._preview_state is None or not prompt.positive:
            return None, 0.0
        with self.torch.inference_mode():
            self.predictor.reset_state(self._preview_state)
        mask, score = self._add_prompts(self._preview_state, prompt)
        return mask, score

    # ── Tracking ──────────────────────────────────────────────────────────────

    def initialize(self, rgb: np.ndarray, prompt: SAM2Prompt) -> SAM2ObjectState:
        if self._track_tmpdir:
            shutil.rmtree(self._track_tmpdir, ignore_errors=True)
        self._track_tmpdir = tempfile.mkdtemp()
        self._write_jpg(self._track_tmpdir, 0, rgb)
        with self.torch.inference_mode():
            self._track_state = self.predictor.init_state(self._track_tmpdir)
        mask, score = self._add_prompts(self._track_state, prompt)
        logging.info(f"SAM2 initialized: area={int(mask.sum())}  score={score:.3f}")
        return SAM2ObjectState(prompt=prompt, mask=mask, score=score)

    def track(self, rgb: np.ndarray, state: SAM2ObjectState) -> SAM2ObjectState:
        frame_tensor = self._preprocess_rgb(rgb)
        with self.torch.inference_mode():
            storage_device = self._track_state.get("storage_device", self._track_state["device"])
            self._track_state["images"] = self.torch.cat(
                [self._track_state["images"], frame_tensor.unsqueeze(0).to(storage_device)], dim=0
            )
            new_idx = self._track_state["num_frames"]
            self._track_state["num_frames"] += 1

            logits = None
            for _, _ids, frame_logits in self.predictor.propagate_in_video(
                self._track_state, start_frame_idx=new_idx, max_frame_num_to_track=1,
            ):
                logits = frame_logits

        if logits is None:
            return state
        return SAM2ObjectState(
            prompt=state.prompt,
            mask=self._dilate(self._mask_from_logits(logits)),
            score=self._score_from_logits(logits),
        )

    def cleanup(self):
        for d in (self._preview_tmpdir, self._track_tmpdir):
            if d:
                shutil.rmtree(d, ignore_errors=True)


# ── Open3D point cloud + bounding box visualizer ─────────────────────────────

class Open3DPoseVisualizer:
    """Non-blocking Open3D window: colored point cloud + OBB + pose axes.

    Bounding box and axes are stored as LineSets so only their point arrays
    need to be swapped each frame — no remove/add-geometry overhead.
    """

    _BOX_EDGES = [
        [0, 1], [1, 2], [2, 3], [3, 0],   # bottom face
        [4, 5], [5, 6], [6, 7], [7, 4],   # top face
        [0, 4], [1, 5], [2, 6], [3, 7],   # verticals
    ]

    def __init__(self, title: str = "PointCloud + Pose", width: int = 1280, height: int = 720):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(title, width=width, height=height)

        self.pcd = o3d.geometry.PointCloud()

        self.bbox_ls = o3d.geometry.LineSet()
        self.bbox_ls.lines = o3d.utility.Vector2iVector(self._BOX_EDGES)
        orange = [1.0, 0.55, 0.0]
        self.bbox_ls.colors = o3d.utility.Vector3dVector([orange] * len(self._BOX_EDGES))

        self.axes_ls = o3d.geometry.LineSet()
        self.axes_ls.lines = o3d.utility.Vector2iVector([[0, 1], [2, 3], [4, 5]])
        self.axes_ls.colors = o3d.utility.Vector3dVector([[1,0,0],[0,1,0],[0,0,1]])

        for geom in (self.pcd, self.bbox_ls, self.axes_ls):
            self.vis.add_geometry(geom)

        opt = self.vis.get_render_option()
        opt.point_size = 2.0
        opt.background_color = np.array([0.08, 0.08, 0.08])

        self._first = True

    def update(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        depth_min: float,
        depth_max: float,
        pose: np.ndarray,        # 4×4 ob_in_cam
        to_origin: np.ndarray,   # 4×4 OBB principal-axes transform
        extents: np.ndarray,     # [ex, ey, ez]
        pcd_stride: int = 3,
        axes_size: float = 0.05,
    ):
        # ── Point cloud ───────────────────────────────────────────────────────
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(0, w, pcd_stride), np.arange(0, h, pcd_stride))
        z = depth[::pcd_stride, ::pcd_stride]
        valid = (z > depth_min) & (z < depth_max) & np.isfinite(z)

        pts = np.stack([
            (u[valid] - K[0, 2]) * z[valid] / K[0, 0],
            (v[valid] - K[1, 2]) * z[valid] / K[1, 1],
            z[valid],
        ], axis=1).astype(np.float64)
        cols = rgb[::pcd_stride, ::pcd_stride][valid].astype(np.float64) / 255.0

        self.pcd.points = o3d.utility.Vector3dVector(pts)
        self.pcd.colors = o3d.utility.Vector3dVector(cols)

        # ── Oriented bounding box ─────────────────────────────────────────────
        box_tf = pose @ np.linalg.inv(to_origin)
        R_b, t_b = box_tf[:3, :3], box_tf[:3, 3]
        ex, ey, ez = extents
        corners_local = np.array([
            [-ex/2, -ey/2, -ez/2], [ ex/2, -ey/2, -ez/2],
            [ ex/2,  ey/2, -ez/2], [-ex/2,  ey/2, -ez/2],
            [-ex/2, -ey/2,  ez/2], [ ex/2, -ey/2,  ez/2],
            [ ex/2,  ey/2,  ez/2], [-ex/2,  ey/2,  ez/2],
        ])
        self.bbox_ls.points = o3d.utility.Vector3dVector(corners_local @ R_b.T + t_b)

        # ── Pose coordinate axes ──────────────────────────────────────────────
        R_p, t_p = pose[:3, :3], pose[:3, 3]
        o = t_p
        self.axes_ls.points = o3d.utility.Vector3dVector(np.array([
            o, o + R_p[:, 0] * axes_size,
            o, o + R_p[:, 1] * axes_size,
            o, o + R_p[:, 2] * axes_size,
        ]))

        for geom in (self.pcd, self.bbox_ls, self.axes_ls):
            self.vis.update_geometry(geom)

        if self._first:
            self.vis.reset_view_point(True)
            self._first = False

        self.vis.poll_events()
        self.vis.update_renderer()

    def destroy(self):
        self.vis.destroy_window()


# ── Visualization helpers ─────────────────────────────────────────────────────

def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=MASK_COLOR, alpha=0.45) -> np.ndarray:
    vis = rgb.copy()
    m = mask.astype(bool)
    fill = np.zeros_like(vis)
    fill[m] = np.array(color, dtype=np.uint8)
    vis[m] = cv2.addWeighted(vis[m], 1.0 - alpha, fill[m], alpha, 0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, color, 2)
    return vis


def draw_hud(
    vis: np.ndarray,
    frame_id: int,
    fps: float,
    state: SAM2ObjectState,
    pose: np.ndarray | None = None,
) -> np.ndarray:
    out = vis.copy()
    cv2.putText(out, f"Frame {frame_id}   FPS {fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    warn = "  [SMALL!]" if int(state.mask.sum()) < 500 else ""
    cv2.putText(out, f"SAM2  area={int(state.mask.sum())}  score={state.score:.3f}{warn}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, MASK_COLOR, 2, cv2.LINE_AA)
    if pose is not None:
        t = pose[:3, 3]
        cv2.putText(out, f"pose  xyz=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 80), 2, cv2.LINE_AA)
    cv2.putText(out, "q=quit  r=re-prompt  s=save  space=pause",
                (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return out


# ── Interactive prompt collection with live mask preview ──────────────────────

def collect_sam2_prompt_live(rgb: np.ndarray, tracker: SAM2VideoTracker) -> SAM2Prompt | None:
    """Collect a SAM2 prompt with live mask preview after every click.

    Controls:
      left-click   add point in current mode
      t            toggle positive / negative mode
      u            undo last point
      ENTER/SPACE  confirm (needs at least one positive point)
      q            abort
    """
    tracker.set_preview_image(rgb)

    prompt = SAM2Prompt()
    mode = "positive"
    needs_update = [False]
    last_mask: list[np.ndarray | None] = [None]
    last_score = [0.0]

    title = "SAM2 prompt | left-click=add | t=toggle +/- | u=undo | ENTER=confirm | q=abort"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if mode == "positive":
                prompt.positive.append((int(x), int(y)))
            else:
                prompt.negative.append((int(x), int(y)))
            needs_update[0] = True

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_mouse)

    while True:
        if needs_update[0]:
            last_mask[0], last_score[0] = tracker.preview_prompt(prompt)
            needs_update[0] = False

        vis = rgb.copy()
        if last_mask[0] is not None:
            vis = overlay_mask(vis, last_mask[0])
        for x, y in prompt.positive:
            cv2.circle(vis, (x, y), 7, POS_COLOR, -1)
            cv2.circle(vis, (x, y), 8, (255, 255, 255), 1)
        for x, y in prompt.negative:
            cv2.drawMarker(vis, (x, y), NEG_COLOR, cv2.MARKER_TILTED_CROSS, 18, 2)
            cv2.circle(vis, (x, y), 10, (255, 255, 255), 1)

        mode_color = POS_COLOR if mode == "positive" else NEG_COLOR
        mode_label = "POSITIVE  (+)" if mode == "positive" else "NEGATIVE  (−)"
        cv2.putText(vis, f"Mode: {mode_label}", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, mode_color, 2, cv2.LINE_AA)
        if last_mask[0] is not None:
            cv2.putText(vis, f"area={int(last_mask[0].sum())}  score={last_score[0]:.3f}",
                        (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, "t=toggle +/-  u=undo  ENTER=confirm  q=abort",
                    (10, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow(title, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(30) & 0xFF

        if key == ord("t"):
            mode = "negative" if mode == "positive" else "positive"
        elif key == ord("u"):
            if mode == "negative" and prompt.negative:
                prompt.negative.pop()
            elif prompt.positive:
                prompt.positive.pop()
            last_mask[0] = None if not prompt.positive else last_mask[0]
            needs_update[0] = bool(prompt.positive)
        elif key in (13, 10, 32):
            if prompt.positive:
                break
        elif key == ord("q"):
            prompt = None
            break

    cv2.destroyWindow(title)
    return prompt


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    code_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default="323622273275")
    parser.add_argument("--mesh_file", default="/home/skim3674/Desktop/Dreamland/gear_stand.obj")
    parser.add_argument("--width",  type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps",    type=int, default=30)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--est_refine_iter",   type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=2)
    parser.add_argument("--debug",     type=int, default=1)
    parser.add_argument("--debug_dir", default=str(code_dir / "debug_sam2_fpose"))
    parser.add_argument("--depth_min", type=float, default=0.05)
    parser.add_argument("--depth_max", type=float, default=1.2)
    parser.add_argument("--min_mask_area", type=int, default=500)
    parser.add_argument("--sam2_root",       default=str(code_dir / "sam2"))
    parser.add_argument("--sam2_config",     default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--sam2_checkpoint", default=str(code_dir / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    parser.add_argument("--sam2_device",     default="cuda")
    parser.add_argument("--sam2_buffer_px",  type=int, default=18)
    parser.add_argument("--save_masks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pcd_stride", type=int, default=3,
                        help="Point cloud decimation stride (larger = faster, sparser).")
    parser.add_argument("--axes_size", type=float, default=0.05,
                        help="Length of pose-axis lines in metres.")
    parser.add_argument("--pose_hz", type=float, default=10.0,
                        help="Rate at which FoundationPose register() is called.")
    args = parser.parse_args()

    set_logging_format()
    set_seed(0)

    debug_dir = Path(args.debug_dir)
    os.makedirs(debug_dir / "masks",     exist_ok=True)
    os.makedirs(debug_dir / "ob_in_cam", exist_ok=True)
    os.makedirs(debug_dir / "frames",    exist_ok=True)

    # ── Mesh + FoundationPose init ────────────────────────────────────────────
    mesh = load_mesh(args.mesh_file)
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=str(debug_dir),
        debug=args.debug,
        glctx=glctx,
    )
    logging.info("FoundationPose initialized")

    # ── Camera ────────────────────────────────────────────────────────────────
    camera = RealSenseD405(args.serial, args.width, args.height, args.fps)
    logging.info(f"Warming up ({args.warmup} frames)…")
    camera.warmup(args.warmup)

    # ── SAM2 ─────────────────────────────────────────────────────────────────
    tracker = SAM2VideoTracker(
        sam2_root=Path(args.sam2_root),
        config=args.sam2_config,
        checkpoint=args.sam2_checkpoint,
        device=args.sam2_device,
        buffer_px=args.sam2_buffer_px,
    )

    # ── Open3D visualizer ─────────────────────────────────────────────────────
    o3d_vis = Open3DPoseVisualizer("PointCloud + FoundationPose")

    # ── Initial prompt + registration ─────────────────────────────────────────
    rgb0, depth0 = camera.read()
    prompt = collect_sam2_prompt_live(rgb0, tracker)
    if prompt is None:
        camera.stop(); tracker.cleanup(); o3d_vis.destroy()
        logging.info("No prompt given — exiting.")
        return

    sam2_state = tracker.initialize(rgb0, prompt)

    if sam2_state.mask.sum() < args.min_mask_area:
        camera.stop(); tracker.cleanup(); o3d_vis.destroy()
        raise RuntimeError(f"Initial mask too small: area={int(sam2_state.mask.sum())}")

    logging.info("Running initial FoundationPose registration…")
    pose = est.register(
        K=camera.K, rgb=rgb0, depth=depth0,
        ob_mask=sam2_state.mask.astype(bool),
        iteration=args.est_refine_iter,
    )
    logging.info(f"Initial pose:\n{pose}")

    init_vis = overlay_mask(rgb0, sam2_state.mask)
    imageio.imwrite(str(debug_dir / "frames" / "000000_init.png"), init_vis)
    cv2.imshow("SAM2 + FoundationPose", cv2.cvtColor(init_vis, cv2.COLOR_RGB2BGR))
    cv2.waitKey(500)

    o3d_vis.update(
        rgb=rgb0, depth=depth0, K=camera.K,
        depth_min=args.depth_min, depth_max=args.depth_max,
        pose=pose, to_origin=to_origin, extents=extents,
        pcd_stride=args.pcd_stride, axes_size=args.axes_size,
    )

    # ── Main loop ─────────────────────────────────────────────────────────────
    frame_id   = 1
    paused     = False
    fps_t      = time.time()
    fps_val    = 0.0
    vis_img    = init_vis
    pose_interval = 1.0 / args.pose_hz
    last_pose_t   = time.time()   # just ran register() above

    try:
        while True:
            if not paused:
                rgb, depth = camera.read()

                # SAM2 mask tracking (every frame)
                sam2_state = tracker.track(rgb, sam2_state)

                # FoundationPose: fresh register at --pose_hz rate
                now = time.time()
                if now - last_pose_t >= pose_interval:
                    pose = est.register(
                        K=camera.K, rgb=rgb, depth=depth,
                        ob_mask=sam2_state.mask.astype(bool),
                        iteration=args.est_refine_iter,
                    )
                    last_pose_t = now

                # Open3D 3-D view
                o3d_vis.update(
                    rgb=rgb, depth=depth, K=camera.K,
                    depth_min=args.depth_min, depth_max=args.depth_max,
                    pose=pose, to_origin=to_origin, extents=extents,
                    pcd_stride=args.pcd_stride, axes_size=args.axes_size,
                )

                # OpenCV 2-D overlay
                vis_img = rgb.copy()
                if sam2_state.mask.sum() >= args.min_mask_area:
                    vis_img = overlay_mask(vis_img, sam2_state.mask)
                else:
                    logging.warning(f"frame {frame_id}: SAM2 mask too small ({int(sam2_state.mask.sum())} px)")

                now = time.time()
                fps_val = 0.9 * fps_val + 0.1 / max(now - fps_t, 1e-6)
                fps_t = now

                vis_img = draw_hud(vis_img, frame_id, fps_val, sam2_state, pose)
                cv2.imshow("SAM2 + FoundationPose", cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

                # Save
                if args.save_masks:
                    cv2.imwrite(
                        str(debug_dir / "masks" / f"{frame_id:06d}.png"),
                        (sam2_state.mask * 255).astype(np.uint8),
                    )
                np.savetxt(str(debug_dir / "ob_in_cam" / f"{frame_id:06d}.txt"), pose.reshape(4, 4))

                frame_id += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = not paused
                logging.info("[paused]" if paused else "[resumed]")
            elif key == ord("r"):
                logging.info("Re-prompting on current frame…")
                rgb_now, depth_now = camera.read()
                new_prompt = collect_sam2_prompt_live(rgb_now, tracker)
                if new_prompt:
                    sam2_state = tracker.initialize(rgb_now, new_prompt)
                    if sam2_state.mask.sum() >= args.min_mask_area:
                        pose = est.register(
                            K=camera.K, rgb=rgb_now, depth=depth_now,
                            ob_mask=sam2_state.mask.astype(bool),
                            iteration=args.est_refine_iter,
                        )
                        logging.info(f"Re-registered pose:\n{pose}")
                    frame_id = 0
            elif key == ord("s"):
                snap = debug_dir / f"snapshot_{frame_id:06d}.png"
                imageio.imwrite(str(snap), vis_img)
                logging.info(f"Saved {snap}")

    finally:
        camera.stop()
        tracker.cleanup()
        o3d_vis.destroy()
        cv2.destroyAllWindows()
        logging.info(f"Done — {frame_id} frames.  Output: {debug_dir}")


if __name__ == "__main__":
    main()
