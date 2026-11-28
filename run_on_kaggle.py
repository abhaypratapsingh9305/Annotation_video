"""Automate uploading a local video, running kaggle_video_annotator.ipynb on Kaggle GPU, and downloading output.mp4."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DATASET_SLUG = "video-annotator-input"
KERNEL_SLUG = "kaggle-video-annotator"
CONFIG_FILE = Path(".kaggle_runner_config.json")


def run_cli(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a Kaggle CLI command and return the completed process."""
    return subprocess.run(args, capture_output=True, text=True, check=check)


def find_local_video(workspace: Path, explicit_path: str | None) -> Path:
    """Locate the input video in input_videos/ or workspace, or validate an explicit path."""
    input_dir = workspace / "input_videos"
    input_dir.mkdir(exist_ok=True)
    (workspace / "outputs").mkdir(exist_ok=True)

    if explicit_path:
        raw_arg = Path(explicit_path).expanduser()
        for candidate in (raw_arg, input_dir / raw_arg, workspace / raw_arg):
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
        raise FileNotFoundError(f"Video file nahi mili: {explicit_path}")

    search_dirs = [input_dir, workspace]
    candidates = []
    for folder in search_dirs:
        candidates.extend(
            sorted(
                p
                for p in folder.iterdir()
                if p.is_file()
                and p.suffix.lower() in VIDEO_EXTENSIONS
                and p.name.lower() != "output.mp4"
            )
        )
    if not candidates:
        raise FileNotFoundError(
            f"'{input_dir}' folder mein koi video file nahi mili. "
            "Apna normal video (e.g. input.mp4) 'input_videos' folder mein rakhein aur dubara chalayein."
        )
    if len(candidates) > 1:
        names = ", ".join(c.name for c in candidates)
        print(f"Multiple videos mile ({names}); pehla video select ho raha hai: {candidates[0].name}")
    return candidates[0]


def ensure_kaggle_cli_and_auth(workspace: Path) -> str:
    """Verify kaggle CLI is installed and credentials exist, returning the Kaggle username."""
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "Kaggle CLI installed nahi hai. Pehle yeh command chalayein:\n"
            "  pip install -U kaggle"
        )

    home_kaggle = Path.home() / ".kaggle"
    config_dir = workspace / "config"
    home_json = home_kaggle / "kaggle.json"
    home_token = home_kaggle / "access_token"
    cfg_json = config_dir / "kaggle.json"
    cfg_token = config_dir / "access_token"
    root_json = workspace / "kaggle.json"
    root_token = workspace / "access_token"
    has_env_token = bool(os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY"))

    # Prefer ~/.kaggle if present, otherwise config/ or workspace root via KAGGLE_CONFIG_DIR
    active_json = None
    if home_json.exists():
        active_json = home_json
    elif cfg_json.exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(config_dir)
        active_json = cfg_json
    elif root_json.exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(workspace)
        active_json = root_json
    elif cfg_token.exists() and not home_token.exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(config_dir)
    elif root_token.exists() and not home_token.exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(workspace)

    if not (active_json or home_token.exists() or cfg_token.exists() or root_token.exists() or has_env_token):
        raise RuntimeError(
            f"Kaggle credentials nahi mile '{home_kaggle}' ya '{config_dir}' mein.\n"
            f"Apni 'kaggle.json' file ko '{cfg_json}' par rakhein."
        )

    if active_json is not None:
        data = json.loads(active_json.read_text(encoding="utf-8"))
        if data.get("username"):
            return str(data["username"]).strip()

    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"].strip()

    cfg_path = config_dir / CONFIG_FILE if config_dir.exists() else workspace / CONFIG_FILE
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        if saved.get("username"):
            return str(saved["username"]).strip()

    username = input("Apna Kaggle username likhein (e.g. johndoe): ").strip()
    if not username:
        raise ValueError("Kaggle username khali nahi ho sakta.")
    cfg_path.write_text(json.dumps({"username": username}, indent=2), encoding="utf-8")
    return username


def resolve_gemini_api_key(workspace: Path) -> str:
    """Locate Gemini API key from env or local config/ without hardcoding secrets in code."""
    for env_name in ("ANNOTATOR_GEMINI_API_KEY", "GEMINI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    for candidate in (workspace / "config" / "gemini_api_key.txt", workspace / "gemini_api_key.txt"):
        if candidate.is_file():
            val = candidate.read_text(encoding="utf-8").strip()
            if val:
                return val
    return ""


def upload_video_dataset(workspace: Path, video_path: Path, username: str) -> str:
    """Create or update a private Kaggle dataset containing the input video."""
    dataset_id = f"{username}/{DATASET_SLUG}"
    stage_dir = workspace / ".kaggle_stage_dataset"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    try:
        shutil.copy2(video_path, stage_dir / video_path.name)
        gemini_key = resolve_gemini_api_key(workspace)
        if gemini_key:
            (stage_dir / "gemini_api_key.txt").write_text(gemini_key, encoding="utf-8")
            print("Gemini API key (config) private dataset ke saath attach ki ja rahi hai...")
        metadata = {
            "title": "Video Annotator Input",
            "id": dataset_id,
            "licenses": [{"name": "CC0-1.0"}],
        }
        (stage_dir / "dataset-metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        exists_check = run_cli(["kaggle", "datasets", "status", dataset_id], check=False)
        if exists_check.returncode == 0:
            print(f"Existing dataset '{dataset_id}' mein naya video upload ho raha hai...")
            res = run_cli(
                [
                    "kaggle",
                    "datasets",
                    "version",
                    "-p",
                    str(stage_dir),
                    "-m",
                    f"Upload {video_path.name}",
                    "--dir-mode",
                    "zip",
                ],
                check=False,
            )
        else:
            print(f"Naya private dataset '{dataset_id}' ban raha hai...")
            res = run_cli(
                [
                    "kaggle",
                    "datasets",
                    "create",
                    "-p",
                    str(stage_dir),
                    "--dir-mode",
                    "zip",
                ],
                check=False,
            )

        if res.returncode != 0:
            raise RuntimeError(f"Dataset upload fail hua:\n{res.stdout}\n{res.stderr}")

        print("Dataset ready hone ka wait ho raha hai...")
        for _ in range(18):
            status_res = run_cli(["kaggle", "datasets", "status", dataset_id], check=False)
            if "ready" in (status_res.stdout + status_res.stderr).lower():
                return dataset_id
            time.sleep(5)
        return dataset_id
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def create_unique_output_dir(workspace: Path, video_stem: str) -> Path:
    """Create a unique timestamped output directory so previous runs are never overwritten."""
    outputs_root = workspace / "outputs"
    outputs_root.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = outputs_root / f"{video_stem}_{stamp}"
    counter = 2
    while candidate.exists():
        candidate = outputs_root / f"{video_stem}_{stamp}_{counter}"
        counter += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def archive_processed_input(workspace: Path, video_path: Path) -> Path | None:
    """Move processed video out of input_videos/ into input_videos/done/ so it is not re-picked accidentally."""
    input_dir = (workspace / "input_videos").resolve()
    resolved_video = video_path.resolve()
    if resolved_video.parent != input_dir:
        return None
    done_dir = input_dir / "done"
    done_dir.mkdir(exist_ok=True)
    target = done_dir / resolved_video.name
    if target.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = done_dir / f"{resolved_video.stem}_{stamp}{resolved_video.suffix}"
    shutil.move(str(resolved_video), str(target))
    return target


def finalize_output_dir(workspace: Path, out_dir: Path, video_path: Path, video_stem: str) -> None:
    """Organize downloaded files cleanly, move weights/logs out of output dir, and print summary."""
    orig_copy = out_dir / f"{video_stem}_original{video_path.suffix}"
    final_mp4 = out_dir / f"{video_stem}_output.mp4"
    final_tracks = out_dir / f"{video_stem}_tracks.json"
    final_meta = out_dir / f"{video_stem}_metadata.json"

    if video_path.resolve() != orig_copy.resolve() and not orig_copy.exists():
        shutil.copy2(video_path, orig_copy)

    for src_name, dst_path in (("output.mp4", final_mp4), ("tracks.json", final_tracks), ("metadata.json", final_meta)):
        src_path = out_dir / src_name
        if src_path.is_file():
            src_path.replace(dst_path)

    raw_log = out_dir / f"{KERNEL_SLUG}.log"
    if raw_log.is_file():
        logs_dir = workspace / "logs"
        logs_dir.mkdir(exist_ok=True)
        raw_log.replace(logs_dir / f"{out_dir.name}_{KERNEL_SLUG}.log")

    models_dir = workspace / "models"
    for pt_file in out_dir.glob("*.pt"):
        models_dir.mkdir(exist_ok=True)
        target_pt = models_dir / pt_file.name
        if target_pt.exists():
            pt_file.unlink()
        else:
            pt_file.replace(target_pt)

    archived = archive_processed_input(workspace, video_path)
    print(f"\nSuccess! Sab files is naye folder mein save ho gayi hain: {out_dir}")
    if orig_copy.is_file():
        print(f"  Original : {orig_copy}")
    if final_mp4.is_file():
        print(f"  Annotated: {final_mp4}")
    if final_tracks.is_file():
        print(f"  Tracks   : {final_tracks}")
    if final_meta.is_file():
        print(f"  Metadata : {final_meta}")
    if archived is not None:
        print(f"  Archived : {archived}")


def push_and_wait_kernel(workspace: Path, username: str, dataset_id: str, video_path: Path) -> None:
    """Push the annotator notebook to Kaggle GPU, wait for completion, and download outputs."""
    notebook_src = find_notebook_path(workspace)

    kernel_id = f"{username}/{KERNEL_SLUG}"
    stage_dir = workspace / ".kaggle_stage_kernel"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    try:
        shutil.copy2(notebook_src, stage_dir / "kaggle_video_annotator.ipynb")
        kernel_meta = {
            "id": kernel_id,
            "title": "Kaggle Video Annotator",
            "code_file": "kaggle_video_annotator.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "machine_shape": "",
            "enable_internet": True,
            "dataset_sources": [dataset_id],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (stage_dir / "kernel-metadata.json").write_text(
            json.dumps(kernel_meta, indent=2), encoding="utf-8"
        )

        print(f"Notebook '{kernel_id}' ko Kaggle T4 GPU par bheja ja raha hai...")
        push_res = run_cli(["kaggle", "kernels", "push", "-p", str(stage_dir)], check=False)
        if push_res.returncode != 0:
            raise RuntimeError(f"Kernel push fail hua:\n{push_res.stdout}\n{push_res.stderr}")
        print(push_res.stdout.strip())
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    print(f"Live % dekhne ke liye link: https://www.kaggle.com/code/{kernel_id}")
    print("Kaggle GPU par processing chal rahi hai (complete hote hi GPU auto-stop ho jayega)...")
    start_ts = time.time()
    network_retry_count = 0
    while True:
        time.sleep(15)
        elapsed = int(time.time() - start_ts)
        mins, secs = divmod(elapsed, 60)
        st = run_cli(["kaggle", "kernels", "status", kernel_id], check=False)
        msg = (st.stdout + st.stderr).strip()
        lower_msg = msg.lower()

        # Local internet/DNS drop handling (e.g. Errno 11001 getaddrinfo failed, connection reset)
        if any(err_kw in lower_msg for err_kw in ["nameresolutionerror", "getaddrinfo failed", "max retries exceeded", "connectionpool", "connection error"]):
            network_retry_count += 1
            print(f"  [{mins:02d}m {secs:02d}s] Local Wi-Fi/Internet brief disconnect, retrying ({network_retry_count}/10)...")
            if network_retry_count > 10:
                raise RuntimeError(f"Local internet connection lost permanently: {msg}")
            continue

        network_retry_count = 0
        status_part = lower_msg.split("status")[-1] if "status" in lower_msg else lower_msg
        print(f"  [{mins:02d}m {secs:02d}s] Status: {msg}")
        if "complete" in status_part:
            break
        if "kernelworkerstatus.failed" in status_part or "kernelworkerstatus.cancelled" in status_part:
            raise RuntimeError(f"Kaggle run fail/cancel ho gaya: {msg}")

    video_stem = video_path.stem
    out_dir = create_unique_output_dir(workspace, video_stem)
    print(f"Output video aur JSON download ho rahe hain -> {out_dir}")
    dl_res = run_cli(
        ["kaggle", "kernels", "output", kernel_id, "-p", str(out_dir), "-o"],
        check=False,
    )
    if dl_res.returncode != 0:
        raise RuntimeError(f"Output download fail hua:\n{dl_res.stdout}\n{dl_res.stderr}")

    finalize_output_dir(workspace, out_dir, video_path, video_stem)


def choose_execution_mode(mode_arg: str | None) -> str:
    """Ask the user whether to run on Kaggle GPU or local CPU."""
    if mode_arg in {"gpu", "cpu"}:
        return mode_arg

    print("\nKahan run karna hai?")
    print("  1) Kaggle GPU (Fast - cloud T4 GPU par chalega) [Recommended]")
    print("  2) Apna Local CPU (Slow - aapke PC par chalega)")
    choice = input("Choice likhein (1 ya 2) [1]: ").strip().lower()
    if choice in {"2", "cpu", "local"}:
        return "cpu"
    return "gpu"


def find_notebook_path(workspace: Path) -> Path:
    """Locate kaggle_video_annotator.ipynb inside notebooks/ or workspace root."""
    notebook_candidates = [
        workspace / "notebooks" / "kaggle_video_annotator.ipynb",
        workspace / "kaggle_video_annotator.ipynb",
    ]
    notebook_src = next((p for p in notebook_candidates if p.is_file()), None)
    if notebook_src is None:
        raise FileNotFoundError(f"Notebook nahi mili: {notebook_candidates[0]}")
    return notebook_src


def ensure_local_cpu_dependencies() -> None:
    """Verify local Python dependencies needed for CPU execution."""
    import importlib.util

    required_modules = {
        "cv2": "opencv-python",
        "torch": "torch",
        "transformers": "transformers>=4.49.0,<4.52.0",
        "ultralytics": "ultralytics",
        "supervision": "supervision==0.25.1",
        "timm": "timm",
        "einops": "einops",
        "accelerate": "accelerate",
        "imageio_ffmpeg": "imageio-ffmpeg",
    }
    missing = [pkg for mod, pkg in required_modules.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return

    print("\nLocal CPU par chalane ke liye yeh packages missing hain:")
    print(" ", " ".join(missing))
    ans = input("Kya abhi install karein? (y/n) [y]: ").strip().lower()
    if ans in {"", "y", "yes"}:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    else:
        raise RuntimeError(
            "Local CPU dependencies install karein:\n"
            f"  pip install {' '.join(f'\"{p}\"' for p in missing)}"
        )


def run_local_cpu(workspace: Path, video_path: Path) -> None:
    """Execute the notebook code directly on the user's local CPU."""
    ensure_local_cpu_dependencies()
    import imageio_ffmpeg

    notebook_src = find_notebook_path(workspace)
    video_stem = video_path.stem
    out_dir = create_unique_output_dir(workspace, video_stem)

    orig_copy = out_dir / f"{video_stem}_original{video_path.suffix}"
    final_mp4 = out_dir / f"{video_stem}_output.mp4"
    final_tracks = out_dir / f"{video_stem}_tracks.json"
    final_meta = out_dir / f"{video_stem}_metadata.json"

    if video_path.resolve() != orig_copy.resolve():
        shutil.copy2(video_path, orig_copy)

    os.environ["ANNOTATOR_INPUT_VIDEO"] = str(video_path)
    os.environ["ANNOTATOR_OUTPUT_MP4"] = str(final_mp4)
    os.environ["ANNOTATOR_TRACKS_JSON"] = str(final_tracks)
    os.environ["ANNOTATOR_METADATA_JSON"] = str(final_meta)
    os.environ["ANNOTATOR_MODELS_DIR"] = str(workspace / "models")
    os.environ["ANNOTATOR_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()
    gemini_key = resolve_gemini_api_key(workspace)
    if gemini_key:
        os.environ["ANNOTATOR_GEMINI_API_KEY"] = gemini_key

    nb = json.loads(notebook_src.read_text(encoding="utf-8"))
    ns: dict = {}
    print(f"\nLocal CPU par processing shuru ho rahi hai -> {out_dir}", flush=True)
    code_cell_num = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        raw_source = cell.get("source", [])
        raw_lines = raw_source.splitlines(True) if isinstance(raw_source, str) else raw_source
        lines = [line for line in raw_lines if not line.lstrip().startswith("!")]
        code = "".join(lines)
        if code.strip():
            code_cell_num += 1
            if code_cell_num == 1:
                print("[1/4] Config load ho raha hai...", flush=True)
            elif code_cell_num == 2:
                print("[2/4] AI Models (Grounding DINO, YOLO11l, Pose) load ho rahe hain... pehli baar download hone mein 2-3 minute lagte hain...", flush=True)
            elif code_cell_num == 3:
                print("[3/4] Video processing shuru ho rahi hai...", flush=True)
            elif code_cell_num == 4:
                print("[4/4] Final video export ho rahi hai...", flush=True)
            exec(compile(code, str(notebook_src), "exec"), ns)

    finalize_output_dir(workspace, out_dir, video_path, video_stem)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Run video annotator on Kaggle GPU or local CPU.")
    parser.add_argument("video", nargs="?", help="Optional path to input video file.")
    parser.add_argument("--mode", choices=["gpu", "cpu"], help="Choose 'gpu' (Kaggle) or 'cpu' (local).")
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parent
    try:
        video_path = find_local_video(workspace, args.video)
        print(f"Selected video: {video_path}")
        mode = choose_execution_mode(args.mode)
        if mode == "cpu":
            run_local_cpu(workspace, video_path)
        else:
            username = ensure_kaggle_cli_and_auth(workspace)
            dataset_id = upload_video_dataset(workspace, video_path, username)
            push_and_wait_kernel(workspace, username, dataset_id, video_path)
        return 0
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
