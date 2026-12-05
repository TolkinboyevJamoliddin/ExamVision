# ExamVision

IUT Artificial Intelligence · SOC4040 · Fall 2026

ExamVision uses one classroom camera to check attendance and flag visible phones. A student shows a QR card, and the app records their first check-in. If a phone stays in view, the app saves an alert for a supervisor to review. The supervisor decides what happened.

## What the project shows

- **QR attendance.** Scan the same demo card twice to see how the app avoids a second check-in.
- **Phone detection.** The starter demo uses YOLOv8n. The project also includes code to train and compare detectors for phones and paper handoffs.
- **One recorded test.** On the phone dataset's test split, the extra phone detector reached 61% precision and 42% recall. In this test, about six in ten detections were correct, and the model found about four in ten labelled phones. Classroom performance still needs a separate test. [Recorded results](experiments.csv)

## Run the starter demo

Use a computer with a graphical desktop and a webcam. Open a terminal in the extracted ExamVision folder. Python 3.10 or 3.11 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python cards.py
python app.py --weights yolov8n.pt --source 0
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Then run the last three commands above. The first run downloads the pretrained weights. For an offline demo, download the checkpoint in advance and pass its local path.

Print a card from `cards/` and show it to the camera twice. The attendance count should increase once. Show a phone for several frames, then press **Q** or **Esc** to finish. Open the newest directory under `sessions/` to inspect the results.

| Output | Contents |
|---|---|
| attendance.csv | First check-in time in seconds, roster ID and name for each scanned student |
| events.csv | Time in seconds, room-level event type and pending review status |

Edit `roster.csv` and rerun `python cards.py` to generate your own cards. The invigilator verifies who presented each card. A visible phone can belong to a staff member or be permitted, so each alert needs human review. If VirtualBox cannot access the webcam, enable camera passthrough or try a local recording with `--source exam.mp4`.

## Prepare classroom data

For a supplemental phone detector, run `python import_phones.py` to build
`dataset/citw-coco/` from [Cellphones in the Wild](https://huggingface.co/datasets/ridgerun-ai/citw-v0.1).
The importer prioritizes narrow phone boxes. CITW does not label the viewing
angle, so include independent classroom recordings of edge-on phones,
partly covered phones, and similar objects such as pens and calculators when
checking performance. CITW's dataset card lists the license as CC BY-NC 2.0.

```powershell
python experiment.py train transfer --name phone-edge --data dataset/citw-coco/data.yaml --epochs 10 --size 416 --batch 8 --freeze 22 --lr 0.0003
python experiment.py eval transfer --data dataset/citw-coco/data.yaml --split test --weights <best.pt>
python app.py --phone-weights <best.pt> --source 0
```

Replace `<best.pt>` with the checkpoint path printed by training. The default
model still runs first for person and phone detection. The supplemental model
checks frames where it did not find a phone. To load the supplemental
checkpoint automatically when running the starter demo, save it as
`phone-edge.pt` next to `app.py`.

Record staged sessions with consenting participants. Include phones in front and back rows, ordinary writing, calculators, students moving their own papers, and two people exchanging a sheet. Keep each recording entirely within one split. For example, ten sessions could be divided into six training, two validation and two test sessions. Include both classes and negative examples in each split.

1. Extract frames into a separate directory for each session, for example with `ffmpeg -i session01.mp4 -vf fps=1 frame_%05d.jpg`.
2. Use a YOLO-compatible annotation tool. Draw a tight box around each visible phone (class 0). For a visible paper handoff, draw one box around the sheet and the two hands involved in the exchange (class 1). Resolve ambiguous frames with a second annotator.
3. Place each image beside its matching label, for example `raw/train/session01/frame_00001.jpg` and `frame_00001.txt`. Each row contains `class x_center y_center width height` in normalized coordinates. Use an empty label file for a reviewed negative image. Use the same layout under `raw/val` and `raw/test`.
4. Run `python prepare.py` to check image readability, duplicate pixels, label bounds and repeated session names across splits. It creates `dataset/data.yaml`. Preserve cleaning examples and counts for the report. Apply augmentation only to training data.

[COCO 2017](https://cocodataset.org/#download) supplies the object categories used by the pretrained baseline. The [Zenodo online exam dataset](https://zenodo.org/records/14606173) provides supplementary examples of phone interaction. Inspect the original annotations before reuse and draw new phone boxes where needed. Record source, terms and changes for any images you actually use.

## Train, compare and run the final model

```bash
python experiment.py train transfer
python experiment.py train scratch
python experiment.py train tiny
python experiment.py eval transfer --weights runs/exam/transfer/weights/best.pt
python experiment.py eval scratch --weights runs/exam/scratch/weights/best.pt
python experiment.py eval tiny --weights runs/exam/tiny/weights/best.pt
```

Use the checkpoint path printed by each run. Transfer starts from COCO weights. Scratch starts from random weights using the standard YOLOv8n architecture. Tiny starts from random weights using the two-scale configuration in `tiny_exam.yaml`. All three use Ultralytics layers, training code and detection loss.

Compare the validation rows in `experiments.csv` using mAP50–95, recall and inference time on the same hardware. Document the selection and trade-off. Then repeat all three evaluation commands with `--split test` on the same held-out classroom sessions. For the live presentation, pass the selected saved checkpoint to the application. For example, if tiny wins:

```bash
python app.py --weights runs/exam/tiny/weights/best.pt --source 0
```

Check room-level event precision and recall against independently recorded time intervals. Count each matched event once. Compare unique QR IDs against a manually checked attendance list. Try a duplicate card and an unknown card. The event filter needs at least two detections spanning 0.6 seconds and resets after a gap longer than 1.5 seconds. Check performance on the presentation laptop, including the back row and low frame rates.

## Attribution and submission

ChatGPT/Codex assisted with the starter source, model configuration and documentation. Disclose reused datasets, weights, software and tools. Document each member's actual contribution to collection, annotation, implementation, training and evaluation. Keep private rosters and classroom footage out of the public repository.

Submit the project brief in the private course Discord space, the training and application source with this README through GitHub, and the report through eClass. Follow the eight-slide sequence in the course guidelines. Present the trained model live on your laptop. Each member should prepare for four individual questions.
