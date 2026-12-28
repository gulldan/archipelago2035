**English** · [Русский](README.ru.md)

# Finding people in aerial images · Archipelago 2035

**Third place, Team KvadricepsAI.** In a high-resolution drone photo, a person may occupy only 10–40 pixels. Resizing the entire image can erase most of that detail. We used YOLO11m to select regions of interest, then ran the detector again on full-resolution crops.

![Five competition scores. At the same input size, our window selection scored 0.6479 and SAHI scored 0.6231.](docs/preview/comparison-en.png)

The last two runs use the same detector and input size. Selecting windows before cutting the image into tiles improved the score by **0.0248** over standard SAHI tiling.

Maksim Kleshchenok [packaged the team’s detector for submission](https://github.com/gulldan/archipelago2035/commit/cbc4d98d66cffc260235befdf73a9b9e253ccf74), including window selection and batch processing of full-resolution crops.

<details>
<summary>All five runs and how the score was calculated</summary>

| Detector | Input size | Inference | Team score |
| --- | ---: | --- | ---: |
| YOLO11m | 640 | Whole frame | 0.2064 |
| YOLO11m | 1230 | Whole frame | 0.3130 |
| YOLO11l | 1230 | Whole frame | 0.3479 |
| YOLO11m | 1536 | SAHI tiles | 0.6231 |
| YOLO11m | 1536 | Our window selection and tiling | **0.6479** |

The [team report on slide 3](pres.pdf#page=3) compares these runs. The team also reported 0.4807 for Faster R-CNN ResNet50-FPNv2 and 0.5042 for TPH-YOLOv5++.

The numbers come from the hackathon report. The [scorer](metric.py) averages F-scores with β = 1 across box overlap thresholds. Slide 9 labels the score mAP, which is a different metric. The original evaluation data and split are absent, so the table is a record of the team's experiments.

</details>

Review all detections manually. An empty result cannot establish that nobody is present.

## Make an annotated preview

Supply an aerial image you have permission to use. Replace `/path/to/aerial.jpg` with its absolute path. This example requires Git, uv, a compatible CUDA build of PyTorch and a visible NVIDIA GPU. [The submission](solution/solution.py) explicitly selects device 0. Its import loads [best.pt](solution/best.pt) relative to the current directory, so run it inside `solution/`. Only load checkpoints you trust.

```bash
git clone https://github.com/gulldan/archipelago2035.git
cd archipelago2035/solution
uv run --no-project --python 3.12 --with 'ultralytics>=8.3,<9' \
  --with torch --with torchvision --with opencv-python python - /path/to/aerial.jpg <<'PY'
import sys
from pathlib import Path

import cv2
import torch

if not torch.cuda.is_available():
    raise SystemExit("The submitted predictor requires a CUDA device.")
from solution import predict

image = cv2.imread(sys.argv[1])
if image is None:
    raise SystemExit("Check the image path.")
height, width = image.shape[:2]
boxes = predict(image)[0]
for box in boxes:
    x, y = box["xc"] * width, box["yc"] * height
    dx, dy = box["w"] * width / 2, box["h"] * height / 2
    cv2.rectangle(image, (round(x-dx), round(y-dy)), (round(x+dx), round(y+dy)), (0, 255, 255), 3)
ok, output = cv2.imencode(".jpg", image)
if not ok:
    raise SystemExit("JPEG encoding failed.")
with Path("preview.jpg").open("xb") as preview:
    preview.write(output.tobytes())
print(len(boxes), "detections in preview.jpg")
PY
```

Open `solution/preview.jpg` to see the proposed boxes in yellow. The example preserves an existing preview. With zero detections, it writes the unmarked image. The repository includes weights and slides but no standalone sample frame. The command supplies dependencies that [pyproject.toml](pyproject.toml) omits. Package versions may differ from the competition environment.

## How inference works

1. A 1280 × 1280 padded preview produces candidate regions at confidence 0.10. We map them back to the original frame, expand by 1.8 and center 1536 × 1536 crops. We suppress overlapping windows and keep up to 64. If the coarse pass produces no windows, we scan a grid with 20% overlap.
2. The detector processes up to four crops per batch with confidence 0.16 and local IoU 0.65. Two CPU pools handle slicing and decoding. The CUDA path warms up two shapes and uses FP16 and channels-last memory layout where available.
3. We map detections to full-image coordinates. When two crops cover the same person, global non-maximum suppression keeps the higher-scoring box at an overlap threshold of 0.55. A box with either side under four pixels is discarded. The initial selection can miss small targets, especially if another target triggered a crop elsewhere.
4. `predict(images)` accepts a NumPy image or list and returns one list per image. Each detection has normalized center and size (`xc`, `yc`, `w`, `h`), `label=0` and `score`. Logs separate window selection, cropping, GPU time, decoding and suppression.

<details>
<summary>Train or evaluate with your own data</summary>

From the repository root, create `dataset.yaml`. Use matching `labels/train` and `labels/val` directories with one text file per image and rows of normalized `class xc yc w h` values.

```yaml
path: /absolute/path/to/yolo_dataset
train: images/train
val: images/val
names:
  0: person
```

[The training script](train_yolo11_v4.py) supports tiled training and copies its best weights to `./best.pt`. Keep them separate from the submitted weights in `solution/`. The team trained on an RTX 4090 with 24 GB of memory. Adjust the batch size to your GPU.

```bash
uv run --no-project --python 3.12 --with 'ultralytics>=8.3,<9' --with albumentations \
  --with torch --with torchvision --with numba --with pandas --with pyyaml \
  --with opencv-python --with tqdm --with pillow python train_yolo11_v4.py train \
  --data dataset.yaml --model m --epochs 20 --batch 8 --imgsz 1536 \
  --tile-train 1 --tile 1024 --stride 512 --pos-frac 0.5 \
  --max-neg 6 --workers 8 --pos-iou-thr 0.2
```

For parameter search or batch inference, replace `train` and the following arguments with one of these subcommands. Supply the validation annotations for `grid`. It writes `grid_search_log.csv` and `best_thresh.json`. The `infer` command runs the experimental tiling path with its own parameters.

```text
grid --model ./best.pt --val-images-dir /path/to/images/val --gt-csv ./val_groundtruth.csv --beta 1.0
infer --model ./best.pt --images-dir /path/to/images/val --out-csv ./predictions.csv --slice-size 1024 --overlap 0.25 --conf 0.10 --iou-nms 0.7 --wbf-iou 0.55 --imgsz 1280
```

[Dataset preparation](prepare_yolo_data.py) · [Metric notebook](metric_counter.ipynb) · [Other training experiments](train_yolo11_v6.py)

</details>

[Original task](https://buildin.ai/share/4af5d8c2-898e-45f4-ab31-8737a9ef2269?code=C017S4) · [Slides on Google Drive](https://drive.google.com/file/d/1W9CSNmujWjeCk7zFkixa3bOproTdh3ou/view) · [VisDrone background](https://docs.ultralytics.com/ru/datasets/detect/visdrone)

[Submitted detector](solution/solution.py) · [Team slides in Russian](pres.pdf)
