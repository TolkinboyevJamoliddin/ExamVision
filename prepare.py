"""Validate labeled frames and build a YOLO dataset without mixing sessions."""
from pathlib import Path
import argparse
import hashlib
import math
import shutil
import tempfile

from PIL import Image
import yaml

CLASSES = ["visible_phone", "paper_handoff"]


def validate_label(path):
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split()
        if len(fields) != 5 or fields[0] not in {"0", "1"}:
            raise ValueError(f"{path}:{line_no} expected class and four coordinates")
        x, y, w, h = map(float, fields[1:])
        bounds = (x - w/2, y - h/2, x + w/2, y + h/2)
        if min(w, h) <= 0 or not all(math.isfinite(v) and -1e-5 <= v <= 1.00001 for v in bounds):
            raise ValueError(f"{path}:{line_no} invalid bounding box")


def prepare(raw, output):
    if output.exists():
        raise ValueError(f"Choose a fresh output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sessions, hashes = {}, set()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        for split in ["train", "val", "test"]:
            images, labels = stage / "images" / split, stage / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            count = 0
            for folder in sorted((raw / split).iterdir()):
                if not folder.is_dir():
                    continue
                if folder.name in sessions:
                    raise ValueError(f"Session present in multiple splits: {folder.name}")
                sessions[folder.name] = split
                for src in sorted(folder.iterdir()):
                    if src.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        continue
                    with Image.open(src) as im:
                        im.load()
                        digest = hashlib.sha256(str(im.size).encode() + im.convert("RGB").tobytes()).digest()
                    if digest in hashes:
                        raise ValueError(f"Duplicate frame, remove or regroup: {src}")
                    hashes.add(digest)
                    label = src.with_suffix(".txt")
                    validate_label(label)
                    count += 1
                    shutil.copyfile(src, images / f"{count:06}{src.suffix.lower()}")
                    shutil.copyfile(label, labels / f"{count:06}.txt")
            if not count:
                raise ValueError(f"No images in {raw / split}")
            print(f"{split}: {count} frames")
        data = {"path": str(output.resolve()), "names": CLASSES,
                **{s: f"images/{s}" for s in ("train", "val", "test")}}
        (stage / "data.yaml").write_text(yaml.safe_dump(data))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    prepare(args.raw, args.out)
