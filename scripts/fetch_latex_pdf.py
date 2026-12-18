#!/usr/bin/env python3
"""Fetch the latest successful LaTeX PDF artifact for the current Git branch."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_ARTIFACT_NAME = "test-latex-pdf"
DEFAULT_FOLDER_NAME = "biometrics_latex_tmp"


def get_default_output_dir() -> Path:
    """Return the platform-specific temporary output directory."""
    if platform.system() == "Linux" and Path("/dev/shm").is_dir():
        return Path("/dev/shm") / DEFAULT_FOLDER_NAME
    return Path(tempfile.gettempdir()) / DEFAULT_FOLDER_NAME


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a command and return its completed process with UTF-8 text output."""
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=True,
        encoding="utf-8",
    )


def ensure_tools() -> None:
    """Verify git and gh CLI are installed and gh is authenticated."""
    for tool in ("git", "gh"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Missing required tool: '{tool}' is not in PATH.")

    auth = run_cmd(["gh", "auth", "status"], check=False)
    if auth.returncode != 0:
        raise RuntimeError(
            "GitHub CLI is not authenticated. Run 'gh auth login' first."
        )


def get_current_branch() -> str:
    """Return the current Git branch name."""
    res = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    branch = res.stdout.strip()
    if not branch or branch == "HEAD":
        raise RuntimeError("Could not determine current branch (detached HEAD?).")
    return branch


def find_latest_success_run(branch: str, workflow: str | None = None) -> dict:
    """Find the most recent completed and successful GitHub Actions run on branch."""
    cmd = [
        "gh",
        "run",
        "list",
        "--branch",
        branch,
        "--status",
        "completed",
        "--limit",
        "20",
        "--json",
        "databaseId,status,conclusion,displayTitle,headSha,createdAt,url,workflowName",
    ]
    if workflow:
        cmd.extend(["--workflow", workflow])

    res = run_cmd(cmd)
    runs = json.loads(res.stdout)
    for run in runs:
        if run.get("conclusion") == "success":
            return run

    raise RuntimeError(f"No successful completed workflow run found on branch '{branch}'.")


def watch_latest_run_if_active(branch: str, workflow: str | None = None) -> None:
    """If the newest run on branch is queued/in_progress, wait for it to finish."""
    cmd = [
        "gh",
        "run",
        "list",
        "--branch",
        branch,
        "--limit",
        "1",
        "--json",
        "databaseId,status,displayTitle",
    ]
    if workflow:
        cmd.extend(["--workflow", workflow])

    res = run_cmd(cmd)
    runs = json.loads(res.stdout)
    if not runs:
        return

    latest = runs[0]
    if latest.get("status") in {"queued", "in_progress", "waiting", "pending"}:
        run_id = str(latest["databaseId"])
        print(f"Waiting for active run {run_id} ({latest.get('displayTitle', '')})...")
        subprocess.run(["gh", "run", "watch", run_id, "--exit-status"], check=False)


def rewrite_synctex_paths(synctex_gz_path: Path, local_latex_dir: Path) -> None:
    """Rewrite GitHub Actions runner paths inside .synctex.gz to the local LaTeX dir."""
    local_prefix = str(local_latex_dir.resolve()).replace("\\", "/").encode("utf-8")
    with gzip.open(synctex_gz_path, "rb") as f:
        data = f.read()

    updated = re.sub(
        rb"/home/runner/work/[^/]+/[^/]+/" + re.escape(local_latex_dir.name.encode("utf-8")),
        local_prefix,
        data,
    )
    if updated != data:
        with gzip.open(synctex_gz_path, "wb") as f:
            f.write(updated)


def download_and_overwrite(run_id: int, artifact_name: str, out_dir: Path) -> list[Path]:
    """Download artifact into a temp directory and overwrite files in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    local_latex_dir = Path(__file__).resolve().parent.parent / "test-latex"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        run_cmd(
            [
                "gh",
                "run",
                "download",
                str(run_id),
                "-n",
                artifact_name,
                "-D",
                str(tmp_path),
            ]
        )

        for src in tmp_path.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(tmp_path)
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            if dst.name.endswith(".synctex.gz") and local_latex_dir.is_dir():
                rewrite_synctex_paths(dst, local_latex_dir)
            written_files.append(dst)

    if not written_files:
        raise RuntimeError(f"Artifact '{artifact_name}' was empty.")
    return written_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and overwrite the latest successful GitHub Actions LaTeX PDF."
    )
    parser.add_argument(
        "-b",
        "--branch",
        help="Git branch to inspect (defaults to current branch).",
    )
    parser.add_argument(
        "-a",
        "--artifact",
        default=DEFAULT_ARTIFACT_NAME,
        help=f"Artifact name to download (default: {DEFAULT_ARTIFACT_NAME}).",
    )
    parser.add_argument(
        "-w",
        "--workflow",
        default=None,
        help="Optional workflow name or filename to filter by.",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=get_default_output_dir(),
        help=f"Output directory (default: {get_default_output_dir()}).",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Wait for an active/in-progress run on the branch before downloading.",
    )
    parser.add_argument(
        "--poll",
        action="store_true",
        help="Continuously poll GitHub Actions and auto-download new successful builds.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=10.0,
        help="Polling interval in seconds when --poll is enabled (default: 10.0).",
    )
    return parser.parse_args()


def get_latest_run(branch: str, workflow: str | None = None) -> dict | None:
    """Return the most recent run (any status) on branch, or None."""
    cmd = [
        "gh",
        "run",
        "list",
        "--branch",
        branch,
        "--limit",
        "1",
        "--json",
        "databaseId,status,conclusion,displayTitle,workflowName,url",
    ]
    if workflow:
        cmd.extend(["--workflow", workflow])

    res = run_cmd(cmd)
    runs = json.loads(res.stdout)
    return runs[0] if runs else None


def poll_loop(
    branch: str,
    artifact_name: str,
    out_dir: Path,
    workflow: str | None,
    interval: float,
) -> int:
    """Continuously poll for new runs and overwrite local output on success."""
    print(f"Polling '{branch}' every {interval:g}s -> {out_dir} (Ctrl+C to stop)")
    last_downloaded_id: int | None = None
    last_reported_state: tuple[int, str, str] | None = None

    while True:
        try:
            latest = get_latest_run(branch, workflow)
            if latest:
                run_id = latest["databaseId"]
                status = latest.get("status", "")
                conclusion = latest.get("conclusion", "") or ""
                state = (run_id, status, conclusion)

                if state != last_reported_state:
                    title = latest.get("displayTitle", "")
                    if status != "completed":
                        print(f"[{time.strftime('%H:%M:%S')}] Compiling #{run_id} ({title}) [{status}]...")
                    elif conclusion == "success" and run_id != last_downloaded_id:
                        print(f"[{time.strftime('%H:%M:%S')}] Build #{run_id} succeeded! Downloading...")
                        files = download_and_overwrite(run_id, artifact_name, out_dir)
                        for path in files:
                            size_kb = os.path.getsize(path) / 1024
                            print(f"  -> Overwritten: {path} ({size_kb:.1f} KB)")
                        last_downloaded_id = run_id
                    elif conclusion != "success":
                        print(
                            f"[{time.strftime('%H:%M:%S')}] Build #{run_id} finished with '{conclusion}': "
                            f"{latest.get('url', '')}"
                        )
                    last_reported_state = state
        except subprocess.CalledProcessError as exc:
            msg = exc.stderr.strip() or exc.stdout.strip() or str(exc)
            print(f"[{time.strftime('%H:%M:%S')}] Poll warning: {msg}", file=sys.stderr)
        except Exception as exc:
            print(f"[{time.strftime('%H:%M:%S')}] Poll error: {exc}", file=sys.stderr)

        try:
            time.sleep(interval)
        except KeyboardInterrupt:
            print("\nStopped polling.")
            return 0


def main() -> int:
    args = parse_args()
    try:
        ensure_tools()
        branch = args.branch or get_current_branch()
        if args.poll:
            return poll_loop(branch, args.artifact, args.out_dir, args.workflow, args.interval)

        if args.watch:
            watch_latest_run_if_active(branch, args.workflow)

        run = find_latest_success_run(branch, args.workflow)
        run_id = run["databaseId"]
        print(
            f"Found latest success run: #{run_id} "
            f"[{run.get('workflowName', '')}] '{run.get('displayTitle', '')}' on '{branch}'"
        )

        files = download_and_overwrite(run_id, args.artifact, args.out_dir)
        for path in files:
            size_kb = os.path.getsize(path) / 1024
            print(f"Saved (overwritten): {path} ({size_kb:.1f} KB)")
        return 0
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr.strip() or exc.stdout.strip() or str(exc)
        print(f"Command failed: {msg}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
