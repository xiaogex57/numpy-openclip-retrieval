"""Recover exactly the course assets listed in assets.json, never Python code."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore(archive, root, manifest):
    # Check every existing destination before installing any file.
    missing = []
    for name, checksum in manifest.items():
        target = root / name
        if target.is_symlink() or not target.resolve().is_relative_to(root):
            raise ValueError(f"unsafe destination: {name}")
        if not target.exists():
            missing.append(name)
        elif not target.is_file() or digest(target) != checksum:
            raise ValueError(f"unequal local file: {name}. Move it aside before retrying.")
    if not missing:
        print(f"SHA-256 OK: {len(manifest)} files already present.")
        return
    if archive is None:
        raise ValueError(f"missing {missing[0]}. Pass the path to Python_Final_Project.zip.")
    # Only copy known files. A failed digest leaves the working tree unchanged.
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=root) as tmp:
        names = z.namelist()
        roots = [n[:-len('openclip.npz')] for n in names
                 if n.split('/')[-1] == 'openclip.npz' and '__MACOSX' not in n]
        if len(roots) != 1:
            raise ValueError("expected one openclip.npz in the course ZIP")
        for name in missing:
            rel = roots[0] + name
            if names.count(rel) != 1:
                raise ValueError(f"expected one {rel}")
            dest = Path(tmp) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(rel) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if digest(dest) != manifest[name]:
                raise ValueError(f"SHA-256 mismatch: {name}. Check the course ZIP version.")
        for name in missing:
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / name).replace(dest)
    print(f"SHA-256 OK: {len(manifest)} files, {len(missing)} restored.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", help="original Python_Final_Project.zip")
    args = parser.parse_args()
    try:
        restore(args.archive, ROOT, json.loads(Path(__file__).with_name("assets.json").read_text()))
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"restore: {error}\n")
