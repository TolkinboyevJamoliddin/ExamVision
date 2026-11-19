import csv
from pathlib import Path
import re


def read_roster(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        students = {}
        for row in csv.DictReader(file):
            key, name = row["student_id"].strip(), row["name"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", key) or key in students or not name:
                raise ValueError(f"Invalid or duplicate roster entry: {key!r}")
            students[key] = name
    if not students:
        raise ValueError("Roster is empty")
    return students


if __name__ == "__main__":
    import argparse
    import qrcode

    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", default="roster.csv")
    args = parser.parse_args()
    folder = Path("cards")
    folder.mkdir(exist_ok=True)
    for key in read_roster(args.roster):
        qrcode.make("EXAM:" + key).save(folder / f"{key}.png")
