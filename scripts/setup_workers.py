"""Explicit setup for original external repositories; does not run during evaluation."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import venv
import zipfile
from pathlib import Path

from factcheck.io import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "alignscore": ("https://github.com/yuh-zha/AlignScore.git", "a0936d5afee642a46b22f6c02a163478447aa493"),
    "qafacteval": (
        "https://github.com/salesforce/QAFactEval.git",
        "01177f11cc05f8b3e75511a0cfa54bac19324d09",
    ),
}


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def clone(name):
    url, commit = REPOS[name]
    repo = ROOT / "vendor" / name
    if not repo.exists():
        run("git", "clone", "--no-checkout", url, repo)
        run("git", "-C", repo, "checkout", "--detach", commit)
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise ValueError(f"Refusing to replace existing repository at another revision: {repo}")
    return repo


def safe_extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not (root / info.filename).resolve().is_relative_to(root):
                    raise ValueError("Archive path traversal")
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive links are not supported")
            z.extractall(destination)
    else:
        with tarfile.open(archive) as t:
            for member in t.getmembers():
                if (
                    not (root / member.name).resolve().is_relative_to(root)
                    or member.issym()
                    or member.islnk()
                    or member.isdev()
                ):
                    raise ValueError("Unsafe archive member")
            t.extractall(destination, filter="data")


def qa_models(include_lerc=False):
    # IDs and directory structure from the pinned official download_models.sh.
    import gdown

    root = ROOT / "artifacts" / "qafacteval_models"
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    ids = {
        "generation": "1vVhRgLtsQDAOmxYhY5PMPnxxHUyCOdQU",
        "answering": "1q2Z3FPP9AYNz0RJKHMlaweNhmLQoyPA8",
    }
    # QAEval defaults to use_lerc=False; our score uses LERC-QUIP, not the old LERC.
    # The two legacy LERC archives do not participate in the configured score.
    if include_lerc:
        ids.update(lerc="193K7v6pjOtuXdlMenQW-RzF6ft-xY2qd", pretraining="1fWBahDT-O1mpsbND300cuZuF73mfObzH")
    artifacts = {}
    for name, id_ in ids.items():
        path = downloads / (name + (".zip" if name == "answering" else ".tar.gz"))
        if not path.exists():
            temporary = str(path) + ".partial"
            if not gdown.download(id=id_, output=temporary, quiet=False, resume=True):
                raise RuntimeError(f"Official download failed: {name}")
            Path(temporary).replace(path)
        artifacts[name] = {"google_drive_id": id_, "sha256": file_hash(path)}
        if name == "answering":
            safe_extract(path, root / "answering")
        else:
            target = (
                root
                / ("generation" if name == "generation" else "lerc")
                / ("pretraining.tar.gz" if name == "pretraining" else "model.tar.gz")
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    os.link(path, target)
                except OSError:
                    shutil.copy2(path, target)
    url = "https://storage.googleapis.com/sfr-qafacteval-research/quip-512-mocha.tar.gz"
    quip = downloads / "quip.tar.gz"
    if not quip.exists():
        temporary = quip.with_suffix(".partial")
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(quip)
    safe_extract(quip, root)
    artifacts["quip"] = {"url": url, "sha256": file_hash(quip)}
    files = {
        str(p.relative_to(root)): file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "downloads" not in p.parts and p.name != "receipt.json"
    }
    write_json(
        root / "receipt.json",
        {
            "repository_commit": REPOS["qafacteval"][1],
            "artifacts": artifacts,
            "files": files,
            "use_lerc": include_lerc,
            "use_lerc_quip": True,
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=REPOS)
    p.add_argument("--models", action="store_true", help="Download original QAFactEval artifacts")
    p.add_argument("--include-lerc", action="store_true", help="Also fetch unused legacy LERC archives")
    p.add_argument("--install-alignscore", action="store_true")
    args = p.parse_args()
    clone(args.backend)
    if args.install_alignscore:
        if args.backend != "alignscore" or sys.version_info[:2] not in ((3, 10), (3, 11)):
            raise ValueError("Use Python 3.10/3.11 for the optional AlignScore environment setup")
        path = ROOT / ".venvs" / "alignscore"
        venv.EnvBuilder(with_pip=True).create(path)
        python = path / "bin/python"
        run(python, "-m", "pip", "install", "-r", ROOT / "workers/alignscore-requirements.txt")
    if args.models:
        if args.backend != "qafacteval":
            raise ValueError("--models applies to QAFactEval; AlignScore weights come from Hugging Face")
        qa_models(args.include_lerc)


if __name__ == "__main__":
    main()
