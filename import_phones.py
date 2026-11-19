"""Build a YOLO dataset from CITW, prioritizing narrow phone boxes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen
import json
import random

import yaml
from PIL import Image
from ultralytics.utils import ROOT

SOURCE = "https://huggingface.co/datasets/ridgerun-ai/citw-v0.1/resolve/main/data"


def download(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as reply:
                return reply.read()
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def aspect(row):
    return max(max(w / h, h / w) for _, _, w, h in row["objects"]["bbox"] if w > 0 and h > 0)


def load_rows(split):
    return [json.loads(line) for line in download(f"{SOURCE}/{split}/metadata.jsonl").splitlines()]


def select_rows(rows, count, rng):
    rows = list(rows)
    rng.shuffle(rows)
    by_aspect = sorted(rows, key=aspect, reverse=True)
    narrow = [row for row in by_aspect if aspect(row) >= 3][:count // 2]
    used = {row["image_id"] for row in narrow}
    ordinary = [row for row in rows if row["image_id"] not in used]
    return narrow + ordinary[:count - len(narrow)]


def save_row(output, cache, split, row, phone_class):
    name = str(row["image_id"])
    jpg = output / "images" / split / f"{name}.jpg"
    txt = output / "labels" / split / f"{name}.txt"
    source_split = "train" if split == "train" else "val"
    cached = jpg if jpg.is_file() else None
    if cached is None and cache is not None:
        cached = cache / "images" / split / jpg.name
    data = cached.read_bytes() if cached is not None and cached.is_file() else download(
        f"{SOURCE}/{source_split}/{row['file_name']}"
    )
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        image.verify()
    labels = []
    for x, y, w, h in row["objects"]["bbox"]:
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + w), min(height, y + h)
        if left < right and top < bottom:
            labels.append(f"{phone_class} {(left + right) / (2 * width):.8f} "
                          f"{(top + bottom) / (2 * height):.8f} "
                          f"{(right - left) / width:.8f} {(bottom - top) / height:.8f}")
    if cached != jpg:
        jpg.write_bytes(data)
    txt.write_text("\n".join(labels) + "\n", encoding="utf-8")


def main(output, cache):
    coco = yaml.safe_load((ROOT / "cfg/datasets/coco.yaml").read_text(encoding="utf-8"))
    names = coco["names"]
    phone_class = next(index for index, name in names.items() if name == "cell phone")
    rng = random.Random(17)
    train = select_rows(load_rows("train"), 280, rng)
    held_out = load_rows("val")
    rng.shuffle(held_out)
    held_out.sort(key=aspect, reverse=True)
    val = select_rows(held_out[::2], 60, rng)
    test = select_rows(held_out[1::2], 60, rng)
    splits = {"train": train, "val": val, "test": test}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for split, rows in splits.items():
            for folder in ("images", "labels"):
                (output / folder / split).mkdir(parents=True, exist_ok=True)
            jobs = [pool.submit(save_row, output, cache, split, row, phone_class) for row in rows]
            for job in jobs:
                job.result()
            manifest = "\n".join(f"./images/{split}/{row['image_id']}.jpg" for row in rows)
            (output / f"{split}.txt").write_text(manifest + "\n", encoding="utf-8")
            print(f"{split}: {len(rows)} images, {sum(aspect(row) >= 3 for row in rows)} with narrow boxes")
    data = {"path": str(output.resolve()), "names": names,
            **{split: f"{split}.txt" for split in splits}}
    (output / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dataset/citw-coco"))
    parser.add_argument("--cache", type=Path, help="Reuse images from an earlier export")
    args = parser.parse_args()
    main(args.out, args.cache)
