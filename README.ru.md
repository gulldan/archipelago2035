[English](README.md) · **Русский**

# Поиск людей на аэрофотоснимках · Архипелаг 2035

**Третье место, команда «Квадрицепс».** На снимке с дрона человек может занимать всего 10–40 пикселей. При уменьшении кадра целиком легко потерять детали. Мы использовали YOLO11m для выбора участков, а затем повторно запускали детектор на фрагментах в исходном разрешении.

![Пять результатов команды. При одинаковом размере входа наш отбор окон дал 0,6479, нарезка SAHI — 0,6231.](docs/preview/comparison-ru.png)

В двух последних экспериментах совпадают и детектор, и размер входа. Предварительный отбор участков перед нарезкой добавил **0,0248** к оценке по сравнению со стандартной нарезкой SAHI.

Максим Клещенок [подготовил к сдаче командный детектор](https://github.com/gulldan/archipelago2035/commit/cbc4d98d66cffc260235befdf73a9b9e253ccf74) с отбором окон и пакетной обработкой фрагментов в исходном разрешении.

<details>
<summary>Пять экспериментов и расчёт оценки</summary>

| Детектор | Размер входа | Обработка | Оценка команды |
| --- | ---: | --- | ---: |
| YOLO11m | 640 | Весь кадр | 0,2064 |
| YOLO11m | 1230 | Весь кадр | 0,3130 |
| YOLO11l | 1230 | Весь кадр | 0,3479 |
| YOLO11m | 1536 | Фрагменты SAHI | 0,6231 |
| YOLO11m | 1536 | Наш отбор окон и нарезка | **0,6479** |

Результаты приведены на [третьем слайде команды](pres.pdf#page=3). Для Faster R-CNN ResNet50-FPNv2 команда получила 0,4807, для TPH-YOLOv5++ — 0,5042.

Числа взяты из отчёта о хакатоне. [Код оценки](metric.py) усредняет F-меру с β = 1 по нескольким порогам пересечения рамок. На слайде 9 оценка подписана как mAP, хотя это другая метрика. Исходная проверочная выборка и её разбиение отсутствуют, поэтому таблица отражает результаты экспериментов команды.

</details>

Проверяйте находки вручную. Пустой результат не гарантирует, что на снимке никого нет.

## Как получить снимок с рамками

Используйте аэрофотоснимок, на обработку которого у вас есть разрешение. Замените `/path/to/aerial.jpg` абсолютным путём к файлу. Нужны Git, uv, сборка PyTorch с подходящей версией CUDA и доступная видеокарта NVIDIA. В [итоговом скрипте](solution/solution.py) явно выбрано устройство 0. При импорте он загружает [best.pt](solution/best.pt) из текущего каталога, поэтому запускайте пример в папке `solution/`. Загружайте веса только из доверенного источника.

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

Откройте `solution/preview.jpg`. Найденные объекты обведены жёлтыми рамками. Пример не перезапишет существующий файл. Если детектор ничего не нашёл, изображение сохранится без рамок. В репозитории есть веса и слайды, отдельного демонстрационного кадра нет. Команда добавляет библиотеки, которых нет в [pyproject.toml](pyproject.toml). Их версии могут отличаться от использованных на хакатоне.

## Как устроен поиск

1. Сначала дополняем уменьшенную копию снимка полями до размера 1280 × 1280 и отбираем области с порогом уверенности 0,10. Возвращаем их в координаты исходного кадра, расширяем в 1,8 раза и центрируем окна 1536 × 1536. После удаления перекрывающихся окон оставляем до 64. Если окон нет, обходим весь кадр с перекрытием 20%.
2. Детектор обрабатывает до четырёх фрагментов за раз с порогом уверенности 0,16 и локальным порогом пересечения IoU 0,65. За нарезку и декодирование отвечают два пула потоков CPU. На GPU прогреваем модель для двух размеров входа, по возможности используем FP16 и размещение каналов в памяти `channels_last`.
3. Переводим найденные рамки в координаты всего снимка. Если один человек попал в соседние фрагменты, глобальное подавление дублей (NMS) оставляет более уверенную рамку при пороге пересечения 0,55. Отбрасываем рамки со стороной меньше четырёх пикселей. На первом проходе можно пропустить маленькую цель, особенно если окно было выбрано в другой части кадра.
4. Функция `predict(images)` принимает массив NumPy или список изображений и возвращает список результатов для каждого кадра. У каждой рамки есть нормированные координаты центра и размеры (`xc`, `yc`, `w`, `h`), `label=0` и `score`. В журнале отдельно видны затраты времени на выбор окон, нарезку, расчёты на GPU, декодирование и удаление дублей.

<details>
<summary>Обучение и оценка на своих данных</summary>

В корне репозитория создайте `dataset.yaml`. В папках `labels/train` и `labels/val` разместите по текстовому файлу на изображение. Формат строки — `class xc yc w h` с нормированными координатами и размерами.

```yaml
path: /absolute/path/to/yolo_dataset
train: images/train
val: images/val
names:
  0: person
```

[Скрипт обучения](train_yolo11_v4.py) поддерживает обучение на фрагментах и копирует лучшие веса в `./best.pt`. Храните их отдельно от сданных весов в `solution/`. Команда обучала модель на RTX 4090 с 24 ГБ памяти. Подберите размер пакета под свою видеокарту.

```bash
uv run --no-project --python 3.12 --with 'ultralytics>=8.3,<9' --with albumentations \
  --with torch --with torchvision --with numba --with pandas --with pyyaml \
  --with opencv-python --with tqdm --with pillow python train_yolo11_v4.py train \
  --data dataset.yaml --model m --epochs 20 --batch 8 --imgsz 1536 \
  --tile-train 1 --tile 1024 --stride 512 --pos-frac 0.5 \
  --max-neg 6 --workers 8 --pos-iou-thr 0.2
```

Для подбора параметров или обработки папки замените `train` и аргументы после него одной из следующих подкоманд. Для `grid` предоставьте разметку проверочной выборки. Результаты сохраняются в `grid_search_log.csv` и `best_thresh.json`. Подкоманда `infer` использует экспериментальный вариант нарезки со своими параметрами.

```text
grid --model ./best.pt --val-images-dir /path/to/images/val --gt-csv ./val_groundtruth.csv --beta 1.0
infer --model ./best.pt --images-dir /path/to/images/val --out-csv ./predictions.csv --slice-size 1024 --overlap 0.25 --conf 0.10 --iou-nms 0.7 --wbf-iou 0.55 --imgsz 1280
```

[Подготовка данных](prepare_yolo_data.py) · [Ноутбук с метрикой](metric_counter.ipynb) · [Другие эксперименты с обучением](train_yolo11_v6.py)

</details>

[Описание задачи](https://buildin.ai/share/4af5d8c2-898e-45f4-ab31-8737a9ef2269?code=C017S4) · [Слайды на Google Drive](https://drive.google.com/file/d/1W9CSNmujWjeCk7zFkixa3bOproTdh3ou/view) · [Описание VisDrone](https://docs.ultralytics.com/ru/datasets/detect/visdrone)

[Детектор команды](solution/solution.py) · [Презентация](pres.pdf)
