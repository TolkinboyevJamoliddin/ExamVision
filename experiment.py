"""Compare three architectures/initializations on an identical classroom split."""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

MODELS = {"transfer": "yolov8n.pt", "scratch": "yolov8n.yaml", "tiny": "tiny_exam.yaml"}


def main(args):
    if args.action == "train":
        model = YOLO(MODELS[args.variant])
        tuning = {}
        if args.lr is not None:
            tuning.update(optimizer="AdamW", lr0=args.lr, warmup_epochs=1)
        model.train(data=args.data, epochs=args.epochs, imgsz=args.size, batch=args.batch,
                    seed=17, deterministic=True, project="runs/exam", name=args.name or args.variant,
                    pretrained=args.variant == "transfer", workers=args.workers,
                    freeze=args.freeze, **tuning)
        print("Best weights:", model.trainer.best)
        return
    if not args.weights or not Path(args.weights).is_file():
        raise ValueError("Pass the saved best.pt with --weights")
    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split, imgsz=args.size, batch=args.batch)
    path = Path("experiments.csv")
    fresh = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.writer(file)
        if fresh:
            writer.writerow(["variant", "weights", "data", "split", "size", "mAP50", "mAP50_95",
                             "precision", "recall", "inference_ms_per_image"])
        writer.writerow([args.variant, args.weights, args.data, args.split, args.size, metrics.box.map50,
                         metrics.box.map, metrics.box.mp, metrics.box.mr, metrics.speed["inference"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "eval"])
    parser.add_argument("variant", choices=MODELS)
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--name", help="Training run name")
    parser.add_argument("--freeze", type=int, help="Number of initial model layers to freeze")
    parser.add_argument("--lr", type=float, help="AdamW learning rate")
    parser.add_argument("--weights")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    main(parser.parse_args())
