#!/usr/bin/env python3
"""
One-file MDVPose pipeline with denoising and animation.

What this file can do:
1) Run AlphaPose on two videos.
2) Run MDVPose on AlphaPose JSON outputs to create per-view X3D.npy files.
3) Align the two views, combine them into Final_MultiView_3D.npy.
4) Denoise the 3D pose sequence with a zero-phase 4th-order Butterworth
   low-pass filter, default cutoff 8 Hz.
5) Export a 3D skeleton animation from the denoised .npy file.

Recommended quick usages:

A. If you already have Final_MultiView_3D.npy and only want denoising:
   python mdvpose_one_file_pipeline.py --mode denoise \
     --input_npy Final_MultiView_3D.npy \
     --output_npy Final_MultiView_3D_denoised.npy \
     --fps 30 --cutoff 8

B. If you already have /content/output/video1/X3D.npy and video2/X3D.npy:
   python mdvpose_one_file_pipeline.py --mode combine \
     --pose1 /content/output/video1/X3D.npy \
     --pose2 /content/output/video2/X3D.npy \
     --output_raw /content/output/Final_MultiView_3D.npy \
     --output_npy /content/output/Final_MultiView_3D_denoised.npy \
     --animation_out /content/output/animation_denoised.mp4 \
     --fps 30 --make_animation

C. Full run from two videos, assuming MDVPose already exists at /content/MDVPose:
   python mdvpose_one_file_pipeline.py --mode all \
     --video1 /content/video1.mp4 --video2 /content/video2.mp4 \
     --mdvpose_dir /content/MDVPose \
     --workdir /content --fps 30 --make_animation
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]


DEFAULT_VIDEO1_GDRIVE_ID = "1dRf9Bd68oY4-m2T21z7Ok4jNJBjMj-lW"
DEFAULT_VIDEO2_GDRIVE_ID = "1Q_l0oeGYzMpsiH75rb2jmdO3N9kjx_fU"
ALPHAPOSE_CFG = "configs/coco/resnet/256x192_res50_lr1e-3_1x.yaml"
ALPHAPOSE_CKPT = "pretrained_models/fast_res50_256x192.pth"
ALPHAPOSE_CKPT_GDRIVE_ID = "1kQhnMRURFiy7NsdS8EFL-8vtqEXOgECn"
YOLO_WEIGHTS = "detector/yolo/data/yolov3-spp.weights"
YOLO_WEIGHTS_GDRIVE_ID = "1D47msNOOiJKvPOXlnpyzdKA3k6E97NTC"
MDVPOSE_CONFIG = "configs/pose3d/MB_ft_h36m.yaml"
MDVPOSE_CKPT = "checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin"


def run_cmd(cmd: Iterable[str] | str, cwd: str | Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    """Run a shell command and stream output."""
    if isinstance(cmd, str):
        printable = cmd
        shell = True
    else:
        cmd = list(cmd)
        printable = " ".join(str(x) for x in cmd)
        shell = False
    print(f"\n[RUN] {printable}")
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, shell=shell, check=check)


def ensure_parent(path: str | Path) -> None:
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def download_gdrive_file(file_id: str, out_path: str | Path) -> None:
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[SKIP] Exists: {out_path}")
        return
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "gdown"])
    run_cmd(["gdown", file_id, "-O", str(out_path)])


def check_gpu_if_requested(require_gpu: bool) -> None:
    if not require_gpu:
        return
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("Torch is not installed. Install torch or run in Colab GPU runtime.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is not available. In Colab: Runtime -> Change runtime type -> T4 GPU.")
    print(f"[OK] GPU available: {torch.cuda.get_device_name(0)}")


def maybe_clone_repo(repo_url: str | None, target_dir: str | Path, name: str) -> None:
    target_dir = Path(target_dir)
    if target_dir.exists():
        print(f"[SKIP] {name} exists: {target_dir}")
        return
    if not repo_url:
        raise FileNotFoundError(
            f"{name} directory not found: {target_dir}. Provide --{name.lower()}_repo or clone it manually."
        )
    ensure_parent(target_dir)
    run_cmd(["git", "clone", repo_url, str(target_dir)])


def install_alphapose(alphapose_dir: str | Path, alphapose_repo: str, rebuild: bool = False) -> None:
    alphapose_dir = Path(alphapose_dir)
    maybe_clone_repo(alphapose_repo, alphapose_dir, "AlphaPose")

    run_cmd([sys.executable, "-m", "pip", "install", "-q", "Cython<3.0", "gdown", "ninja", "cython_bbox", "pycocotools"])

    setup_py = alphapose_dir / "setup.py"
    if setup_py.exists():
        text = setup_py.read_text(errors="ignore")
        if "halpecocotools" in text:
            text = "\n".join(line for line in text.splitlines() if "halpecocotools" not in line) + "\n"
            setup_py.write_text(text)
            print("[OK] Removed halpecocotools line from AlphaPose setup.py")

    try:
        import pycocotools  # type: ignore
        import site
        src = Path(pycocotools.__file__).parent
        targets = [Path(p) / "halpecocotools" for p in site.getsitepackages()]
        for dst in targets:
            if not dst.exists():
                shutil.copytree(src, dst)
                print(f"[OK] Created halpecocotools shim: {dst}")
                break
    except Exception as exc:
        print(f"[WARN] Could not create halpecocotools shim automatically: {exc}")

    cuda_paths = glob.glob("/usr/local/cuda-*")
    if cuda_paths:
        os.environ["CUDA_HOME"] = cuda_paths[0]
        os.environ["PATH"] = str(Path(cuda_paths[0]) / "bin") + os.pathsep + os.environ.get("PATH", "")
        print(f"[OK] CUDA_HOME={os.environ['CUDA_HOME']}")

    build_marker = alphapose_dir / "build"
    if rebuild or not build_marker.exists():
        if rebuild and build_marker.exists():
            shutil.rmtree(build_marker)
        run_cmd([sys.executable, "setup.py", "build", "develop"], cwd=alphapose_dir)
    else:
        print("[SKIP] AlphaPose build folder already exists. Use --rebuild_alphapose to rebuild.")

    (alphapose_dir / "pretrained_models").mkdir(exist_ok=True)
    (alphapose_dir / "detector/yolo/data").mkdir(parents=True, exist_ok=True)
    download_gdrive_file(ALPHAPOSE_CKPT_GDRIVE_ID, alphapose_dir / ALPHAPOSE_CKPT)
    download_gdrive_file(YOLO_WEIGHTS_GDRIVE_ID, alphapose_dir / YOLO_WEIGHTS)


def run_alphapose_for_video(alphapose_dir: str | Path, video_path: str | Path, outdir: str | Path) -> None:
    alphapose_dir = Path(alphapose_dir)
    video_path = Path(video_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / "alphapose-results.json"
    if json_path.exists() and json_path.stat().st_size > 0:
        print(f"[SKIP] AlphaPose JSON exists: {json_path}")
        return
    run_cmd([
        sys.executable, "scripts/demo_inference.py",
        "--cfg", ALPHAPOSE_CFG,
        "--checkpoint", ALPHAPOSE_CKPT,
        "--video", str(video_path),
        "--outdir", str(outdir),
        "--sp",
    ], cwd=alphapose_dir)


def patch_mdvpose_render(mdvpose_dir: str | Path) -> None:
    infer_path = Path(mdvpose_dir) / "infer_wild.py"
    if not infer_path.exists():
        raise FileNotFoundError(f"Cannot find {infer_path}")
    text = infer_path.read_text(errors="ignore")
    if "render_and_save(results_all)" in text:
        text = text.replace("render_and_save(results_all)", "# render_and_save(results_all)")
        infer_path.write_text(text)
        print("[OK] Patched infer_wild.py to skip built-in render_and_save")
    else:
        print("[SKIP] infer_wild.py render call already patched or not found")


def run_mdvpose_for_video(
    mdvpose_dir: str | Path,
    video_path: str | Path,
    json_path: str | Path,
    out_path: str | Path,
) -> None:
    mdvpose_dir = Path(mdvpose_dir)
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    x3d_path = out_path / "X3D.npy"
    if x3d_path.exists() and x3d_path.stat().st_size > 0:
        print(f"[SKIP] MDVPose X3D exists: {x3d_path}")
        return

    config = mdvpose_dir / MDVPOSE_CONFIG
    ckpt = mdvpose_dir / MDVPOSE_CKPT
    if not config.exists():
        raise FileNotFoundError(f"Missing MDVPose config: {config}")
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing MDVPose checkpoint: {ckpt}")

    patch_mdvpose_render(mdvpose_dir)
    run_cmd([
        sys.executable, "infer_wild.py",
        "--vid_path", str(video_path),
        "--json_path", str(json_path),
        "--out_path", str(out_path),
        "--config", str(config),
        "--evaluate", str(ckpt),
    ], cwd=mdvpose_dir)


def fill_invalid_1d(y: np.ndarray) -> np.ndarray:
    y = y.astype(np.float64, copy=True)
    ok = np.isfinite(y)
    if ok.all():
        return y
    if not ok.any():
        return np.zeros_like(y, dtype=np.float64)
    x = np.arange(len(y))
    y[~ok] = np.interp(x[~ok], x[ok], y[ok])
    return y


def butterworth_lowpass_pose(pose: np.ndarray, fps: float, cutoff_hz: float = 8.0, order: int = 4) -> np.ndarray:
    try:
        from scipy.signal import butter, sosfiltfilt
    except Exception as exc:
        raise RuntimeError("scipy is required. Install it with: pip install scipy") from exc

    pose = np.asarray(pose)
    if pose.ndim != 3 or pose.shape[-1] != 3:
        raise ValueError(f"Expected pose shape (frames, joints, 3), got {pose.shape}")
    if pose.shape[0] < 5:
        raise ValueError("Need at least 5 frames for filtering")

    nyquist = fps / 2.0
    if cutoff_hz >= nyquist:
        raise ValueError(
            f"cutoff_hz={cutoff_hz} must be smaller than fps/2={nyquist}. "
            "Example: with fps=30, cutoff=8 is valid. With fps<=16, lower cutoff."
        )

    flat = pose.reshape(pose.shape[0], -1).astype(np.float64)
    for c in range(flat.shape[1]):
        flat[:, c] = fill_invalid_1d(flat[:, c])

    sos = butter(order, cutoff_hz, btype="lowpass", fs=fps, output="sos")
    filtered = sosfiltfilt(sos, flat, axis=0)
    return filtered.reshape(pose.shape).astype(np.float32)


def jitter_report(pose: np.ndarray) -> Dict[str, float]:
    vel = np.linalg.norm(np.diff(pose, axis=0), axis=2)
    acc = np.linalg.norm(np.diff(pose, n=2, axis=0), axis=2)
    return {
        "velocity_median": float(np.nanmedian(vel)),
        "velocity_p95": float(np.nanpercentile(vel, 95)),
        "acceleration_median": float(np.nanmedian(acc)),
        "acceleration_p95": float(np.nanpercentile(acc, 95)),
    }


def print_jitter_report(before: np.ndarray, after: np.ndarray) -> None:
    b = jitter_report(before)
    a = jitter_report(after)
    print("\nJitter report")
    print("Before:", b)
    print("After :", a)
    if b["acceleration_p95"] > 0:
        reduction = 100.0 * (1.0 - a["acceleration_p95"] / b["acceleration_p95"])
        print(f"P95 acceleration reduction: {reduction:.2f}%")


def denoise_file(input_npy: str | Path, output_npy: str | Path, fps: float, cutoff: float, order: int) -> np.ndarray:
    pose = np.load(input_npy)
    filtered = butterworth_lowpass_pose(pose, fps=fps, cutoff_hz=cutoff, order=order)
    ensure_parent(output_npy)
    np.save(output_npy, filtered)
    print(f"[OK] Saved denoised pose: {output_npy}, shape={filtered.shape}")
    print_jitter_report(pose, filtered)
    return filtered


def align_and_combine(
    pose1: np.ndarray,
    pose2: np.ndarray,
    alignment: str = "sequence",
) -> Tuple[np.ndarray, Dict[str, float]]:
    try:
        from scipy.spatial import procrustes
    except Exception as exc:
        raise RuntimeError("scipy is required. Install it with: pip install scipy") from exc

    min_frames = min(pose1.shape[0], pose2.shape[0])
    pose1 = pose1[:min_frames]
    pose2 = pose2[:min_frames]

    if pose1.ndim != 3 or pose2.ndim != 3 or pose1.shape[-1] != 3 or pose2.shape[-1] != 3:
        raise ValueError(f"Expected both poses to have shape (frames, joints, 3), got {pose1.shape} and {pose2.shape}")
    if pose1.shape[1] != pose2.shape[1]:
        raise ValueError(f"Different joint counts: {pose1.shape[1]} vs {pose2.shape[1]}")

    if alignment == "sequence":
        mtx1, mtx2, disparity = procrustes(pose1.reshape(-1, 3), pose2.reshape(-1, 3))
        aligned_pose1 = mtx1.reshape(min_frames, pose1.shape[1], 3)
        aligned_pose2 = mtx2.reshape(min_frames, pose2.shape[1], 3)
        stats = {"mean_disparity": float(disparity), "frames": float(min_frames)}
    elif alignment == "frame":
        aligned_pose1 = np.zeros_like(pose1, dtype=np.float64)
        aligned_pose2 = np.zeros_like(pose2, dtype=np.float64)
        disparities = []
        for i in range(min_frames):
            mtx1, mtx2, disparity = procrustes(pose1[i], pose2[i])
            aligned_pose1[i] = mtx1
            aligned_pose2[i] = mtx2
            disparities.append(disparity)
        stats = {"mean_disparity": float(np.mean(disparities)), "frames": float(min_frames)}
    else:
        raise ValueError("alignment must be 'sequence' or 'frame'")

    final = ((aligned_pose1 + aligned_pose2) / 2.0).astype(np.float32)
    return final, stats


def combine_files(
    pose1_path: str | Path,
    pose2_path: str | Path,
    output_raw: str | Path,
    output_npy: str | Path,
    fps: float,
    cutoff: float,
    order: int,
    alignment: str,
    prefilter_views: bool,
) -> np.ndarray:
    pose1 = np.load(pose1_path)
    pose2 = np.load(pose2_path)
    print(f"[INFO] pose1={pose1.shape}, pose2={pose2.shape}")

    if prefilter_views:
        print("[INFO] Prefiltering each view before alignment")
        pose1 = butterworth_lowpass_pose(pose1, fps=fps, cutoff_hz=cutoff, order=order)
        pose2 = butterworth_lowpass_pose(pose2, fps=fps, cutoff_hz=cutoff, order=order)

    raw_final, stats = align_and_combine(pose1, pose2, alignment=alignment)
    ensure_parent(output_raw)
    np.save(output_raw, raw_final)
    print(f"[OK] Saved combined raw pose: {output_raw}, shape={raw_final.shape}")
    print(f"[INFO] Alignment stats: {stats}")

    denoised = butterworth_lowpass_pose(raw_final, fps=fps, cutoff_hz=cutoff, order=order)
    ensure_parent(output_npy)
    np.save(output_npy, denoised)
    print(f"[OK] Saved combined + denoised pose: {output_npy}, shape={denoised.shape}")
    print_jitter_report(raw_final, denoised)
    return denoised


def render_animation(
    input_npy: str | Path,
    animation_out: str | Path,
    fps: float = 30.0,
    step: int = 1,
    elev: float = 15.0,
    azim: float = 45.0,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

    data = np.load(input_npy)
    if data.ndim != 3 or data.shape[-1] != 3:
        raise ValueError(f"Expected input shape (frames, joints, 3), got {data.shape}")

    mins = np.min(data, axis=(0, 1))
    maxs = np.max(data, axis=(0, 1))
    max_range = float(np.max(maxs - mins))
    center = (maxs + mins) / 2.0
    padding = max_range * 0.1
    axes_limits = [center - (max_range / 2.0) - padding, center + (max_range / 2.0) + padding]

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim3d([axes_limits[0][0], axes_limits[1][0]])
    ax.set_ylim3d([axes_limits[0][2], axes_limits[1][2]])
    ax.set_zlim3d([-axes_limits[1][1], -axes_limits[0][1]])
    ax.set_xlabel("Width X")
    ax.set_ylabel("Depth Z")
    ax.set_zlabel("Height Y")
    ax.view_init(elev=elev, azim=azim)

    lines = [ax.plot([], [], [], "o-", lw=3)[0] for _ in SKELETON_EDGES]

    def init():
        for line in lines:
            line.set_data([], [])
            line.set_3d_properties([])
        return lines

    frames = list(range(0, len(data), max(1, int(step))))

    def update(frame_idx: int):
        pose = data[frame_idx]
        for line, (j1, j2) in zip(lines, SKELETON_EDGES):
            x = [pose[j1, 0], pose[j2, 0]]
            y = [pose[j1, 2], pose[j2, 2]]
            z = [-pose[j1, 1], -pose[j2, 1]]
            line.set_data(x, y)
            line.set_3d_properties(z)
        ax.set_title(f"Frame: {frame_idx}")
        return lines

    ani = FuncAnimation(
        fig,
        update,
        frames=frames,
        init_func=init,
        blit=True,
        interval=1000.0 / fps,
    )

    animation_out = Path(animation_out)
    ensure_parent(animation_out)
    suffix = animation_out.suffix.lower()
    if suffix == ".gif":
        ani.save(str(animation_out), writer=PillowWriter(fps=fps))
    elif suffix == ".html":
        html = ani.to_jshtml(fps=fps)
        animation_out.write_text(html, encoding="utf-8")
    else:
        try:
            ani.save(str(animation_out), writer=FFMpegWriter(fps=fps, bitrate=1800))
        except Exception as exc:
            fallback = animation_out.with_suffix(".gif")
            print(f"[WARN] MP4 export failed: {exc}")
            print(f"[INFO] Saving GIF fallback: {fallback}")
            ani.save(str(fallback), writer=PillowWriter(fps=fps))
            animation_out = fallback
    plt.close(fig)
    print(f"[OK] Saved animation: {animation_out}")


def run_full_pipeline(args: argparse.Namespace) -> None:
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    check_gpu_if_requested(args.require_gpu)

    alphapose_dir = Path(args.alphapose_dir)
    if not alphapose_dir.is_absolute():
        alphapose_dir = workdir / alphapose_dir
    mdvpose_dir = Path(args.mdvpose_dir)
    if not mdvpose_dir.is_absolute():
        mdvpose_dir = workdir / mdvpose_dir

    # Prepare videos. If --video1/--video2 are not provided, use the original Google Drive ids.
    video1 = Path(args.video1) if args.video1 else workdir / "video1.mp4"
    video2 = Path(args.video2) if args.video2 else workdir / "video2.mp4"
    if args.video1 is None:
        download_gdrive_file(args.video1_gdrive_id, video1)
    if args.video2 is None:
        download_gdrive_file(args.video2_gdrive_id, video2)

    install_alphapose(alphapose_dir, args.alphapose_repo, rebuild=args.rebuild_alphapose)

    # MDVPose repo is not cloned here by default because different forks/checkpoints exist.
    # Provide --mdvpose_repo if you want this script to clone it automatically.
    maybe_clone_repo(args.mdvpose_repo, mdvpose_dir, "MDVPose")

    alpha_out1 = workdir / "alpha_out1"
    alpha_out2 = workdir / "alpha_out2"
    run_alphapose_for_video(alphapose_dir, video1, alpha_out1)
    run_alphapose_for_video(alphapose_dir, video2, alpha_out2)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_video1 = output_dir / "video1"
    out_video2 = output_dir / "video2"
    run_mdvpose_for_video(mdvpose_dir, video1, alpha_out1 / "alphapose-results.json", out_video1)
    run_mdvpose_for_video(mdvpose_dir, video2, alpha_out2 / "alphapose-results.json", out_video2)

    denoised = combine_files(
        pose1_path=out_video1 / "X3D.npy",
        pose2_path=out_video2 / "X3D.npy",
        output_raw=args.output_raw,
        output_npy=args.output_npy,
        fps=args.fps,
        cutoff=args.cutoff,
        order=args.order,
        alignment=args.alignment,
        prefilter_views=not args.no_prefilter_views,
    )
    _ = denoised

    if args.make_animation:
        render_animation(args.output_npy, args.animation_out, fps=args.fps, step=args.animation_step)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="One-file MDVPose + Butterworth denoise + animation pipeline")
    p.add_argument("--mode", choices=["all", "combine", "denoise", "animate"], default="denoise")

    # Common pose/animation options.
    p.add_argument("--fps", type=float, default=30.0, help="Video FPS / sampling frequency in Hz")
    p.add_argument("--cutoff", type=float, default=8.0, help="Butterworth low-pass cutoff in Hz")
    p.add_argument("--order", type=int, default=4, help="Butterworth filter order")
    p.add_argument("--input_npy", default="Final_MultiView_3D.npy", help="Input .npy for denoise/animate mode")
    p.add_argument("--output_npy", default="/content/output/Final_MultiView_3D_denoised.npy", help="Denoised output .npy")
    p.add_argument("--make_animation", action="store_true", help="Render animation after denoise/combine/all")
    p.add_argument("--animation_out", default="/content/output/animation_denoised.mp4")
    p.add_argument("--animation_step", type=int, default=1, help="Use 1 for every frame, 2 for every other frame, etc.")

    # Combine mode options.
    p.add_argument("--pose1", default="/content/output/video1/X3D.npy")
    p.add_argument("--pose2", default="/content/output/video2/X3D.npy")
    p.add_argument("--output_raw", default="/content/output/Final_MultiView_3D.npy")
    p.add_argument("--alignment", choices=["sequence", "frame"], default="sequence",
                   help="sequence is smoother; frame reproduces the original notebook logic")
    p.add_argument("--no_prefilter_views", action="store_true",
                   help="Disable denoising each view before alignment")

    # Full pipeline options.
    p.add_argument("--workdir", default="/content")
    p.add_argument("--output_dir", default="/content/output")
    p.add_argument("--video1", default=None, help="Path to video1. If omitted, downloads the default video1 from Google Drive.")
    p.add_argument("--video2", default=None, help="Path to video2. If omitted, downloads the default video2 from Google Drive.")
    p.add_argument("--video1_gdrive_id", default=DEFAULT_VIDEO1_GDRIVE_ID)
    p.add_argument("--video2_gdrive_id", default=DEFAULT_VIDEO2_GDRIVE_ID)
    p.add_argument("--alphapose_dir", default="/content/AlphaPose")
    p.add_argument("--alphapose_repo", default="https://github.com/MVIG-SJTU/AlphaPose.git")
    p.add_argument("--rebuild_alphapose", action="store_true")
    p.add_argument("--mdvpose_dir", default="/content/MDVPose")
    p.add_argument("--mdvpose_repo", default=None,
                   help="Optional MDVPose git URL. If omitted, /content/MDVPose must already exist.")
    p.add_argument("--require_gpu", action="store_true", help="Fail early if CUDA GPU is not available")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "denoise":
        denoise_file(args.input_npy, args.output_npy, fps=args.fps, cutoff=args.cutoff, order=args.order)
        if args.make_animation:
            render_animation(args.output_npy, args.animation_out, fps=args.fps, step=args.animation_step)
    elif args.mode == "animate":
        render_animation(args.input_npy, args.animation_out, fps=args.fps, step=args.animation_step)
    elif args.mode == "combine":
        combine_files(
            pose1_path=args.pose1,
            pose2_path=args.pose2,
            output_raw=args.output_raw,
            output_npy=args.output_npy,
            fps=args.fps,
            cutoff=args.cutoff,
            order=args.order,
            alignment=args.alignment,
            prefilter_views=not args.no_prefilter_views,
        )
        if args.make_animation:
            render_animation(args.output_npy, args.animation_out, fps=args.fps, step=args.animation_step)
    elif args.mode == "all":
        run_full_pipeline(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
