"""Switch only pending CPU/verifier/JE dependencies; J0 is protected and read only.

Run on the login node: this performs small metadata/SQLite backup operations and
submits Slurm jobs. All model computation runs in CPU Slurm allocations.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def job_record(job):
    value = subprocess.check_output(["scontrol", "show", "job", "-o", str(job)], text=True)
    if not re.search(r"UserId=" + re.escape(getpass.getuser()) + r"\(", value):
        raise ValueError("Refusing to change another user's job")
    return value


def rows(path):
    db = sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True, timeout=30)
    try:
        return dict(db.execute("SELECT key,payload FROM items"))
    finally:
        db.close()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--run-receipt", type=Path, required=True)
    p.add_argument("--j0-job", type=int, required=True)
    p.add_argument("--gpu-job", type=int, required=True)
    p.add_argument("--old-cpu-array", type=int, required=True)
    p.add_argument("--je-job", type=int, required=True)
    args = p.parse_args()
    ids = [args.j0_job, args.gpu_job, args.old_cpu_array, args.je_job]
    if len(set(ids)) != 4:
        raise ValueError("All four job IDs must be different")
    root = Path(__file__).resolve().parents[1]
    folder = args.run_receipt.resolve().parent
    run = Path(json.loads(args.run_receipt.read_text())["pilot_run"])
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["kind"] != "pilot":
        raise ValueError("Expected an existing pilot")
    for relative, expected in manifest["code"]["source_files"].items():
        if sha(root / relative) != expected:
            raise ValueError("Frozen experiment source changed: " + relative)
    previous = {str(job): job_record(job) for job in ids}
    for job in (args.gpu_job, args.old_cpu_array, args.je_job):
        if "JobState=PENDING " not in previous[str(job)]:
            raise ValueError("Only pending verifier/CPU/JE jobs may be migrated")
    if not (
        "JobState=RUNNING " in previous[str(args.j0_job)]
        or "JobState=COMPLETED " in previous[str(args.j0_job)]
    ):
        raise ValueError("J0 must already be running or complete; it will never be restarted here")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt = folder / f"parallel_cpu_activation_{stamp}.json"
    state = json.loads((run / "pilot_state.json").read_text())
    original_db = Path(state["judge_only_run"]) / "predictions.sqlite"
    backup = folder / f"J0_before_parallel_cpu_{stamp}.sqlite"
    source = sqlite3.connect("file:" + str(original_db) + "?mode=ro", uri=True, timeout=30)
    destination = sqlite3.connect(backup)
    try:
        source.backup(destination)
    finally:
        destination.close()
        source.close()
    before = rows(backup)
    manifest_sha = sha(run / "manifest.json")
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "original_pilot": str(run),
        "pilot_identity": manifest["identity"],
        "pilot_manifest_sha256": manifest_sha,
        "before_jobs": previous,
        "protected_j0_job": args.j0_job,
        "j0_backup": str(backup),
        "j0_backup_sha256": sha(backup),
        "j0_saved_rows_before": len(before),
        "j0_row_hashes_before": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in before.items()},
        "orchestration_files": {
            str(path.relative_to(root)): sha(path)
            for path in sorted((root / "operations").glob("*"))
            if path.is_file()
        },
        "steps": [],
    }

    def persist():
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(receipt)

    def control(*values):
        # No mutation can target the running baseline, even with a mistaken call.
        if str(args.j0_job) in values or f"JobId={args.j0_job}" in values:
            raise ValueError("J0 mutations are prohibited")
        subprocess.run(["scontrol", *values], check=True)
        record["steps"].append(["scontrol", *values])
        persist()

    persist()
    try:
        control("hold", str(args.old_cpu_array))
        command = [
            "sbatch",
            "--parsable",
            "--hold",
            "--job-name=fc-pilot-cpu",
            "--partition=minor",
            "--qos=minor_student_prio",
            "--gres=none",
            "--cpus-per-task=2",
            "--mem=8G",
            "--time=12:00:00",
            "--array=0-8%4",
            "--chdir=" + str(root),
            "--output=" + str(folder / "cpu-parallel-%A_%a.log"),
            str(root / "operations/cluster_cpu_parallel.sh"),
            str(args.run_receipt.resolve()),
        ]
        # --chdir sets WorkDir; SLURM_SUBMIT_DIR still comes from the submitter's cwd.
        new = int(subprocess.check_output(command, text=True, cwd=root).strip().split(";")[0])
        record["new_cpu_array"] = new
        record["array_tasks"] = {
            "0": "entities, all 1000 examples",
            "1-8": "QAFactEval shards 0-7, 125 examples each",
        }
        record["steps"].append(command)
        persist()
        # Entity task finishes before the original GPU stage can reuse its receipt.
        control("update", f"JobId={args.gpu_job}", f"Dependency=afterok:{args.j0_job}:{new}_0")
        control("update", f"JobId={args.je_job}", f"Dependency=afterok:{args.gpu_job}:{new}")
        subprocess.run(["scancel", str(args.old_cpu_array)], check=True)
        record["steps"].append(["scancel", str(args.old_cpu_array)])
        persist()
        control("release", str(new))
        after = rows(original_db)
        if any(after.get(k) != v for k, v in before.items()) or sha(run / "manifest.json") != manifest_sha:
            raise ValueError("Existing J0 predictions or parent identity changed")
        record.update(status="activated", j0_saved_rows_after=len(after), all_previous_j0_rows_preserved=True)
        record["after_jobs"] = {
            str(job): job_record(job) for job in (args.j0_job, args.gpu_job, new, args.je_job)
        }
        persist()
        print(
            json.dumps(
                {
                    "status": "activated",
                    "new_cpu_array": new,
                    "j0_rows_before": len(before),
                    "j0_rows_after": len(after),
                    "receipt": str(receipt),
                },
                indent=2,
            )
        )
    except BaseException as exc:
        record["status"] = "needs_attention"
        record["error"] = repr(exc)
        persist()
        raise


if __name__ == "__main__":
    main()
