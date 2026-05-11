# YOLOv5 From Scratch

Triển khai lại kiến trúc **YOLOv5** hoàn toàn từ đầu bằng PyTorch thuần — không phụ thuộc vào repo Ultralytics. Dự án được xây dựng với mục đích học tập và nghiên cứu sâu về cách hoạt động bên trong của mô hình YOLO.

---

## ✨ Đặc Điểm

- **100% PyTorch thuần** — Không dùng config YAML để xây model, toàn bộ kiến trúc được định nghĩa rõ ràng bằng Python
- **Kiến trúc module hóa** — Backbone, Neck (PAN), Head được tách riêng thành từng module độc lập
- **Multi-scale Detection** — Phát hiện vật thể trên 3 tầng feature map (P3/P4/P5) với stride 8, 16, 32
- **Anchor-based** — Sử dụng 9 anchors (3 anchor × 3 scale) theo chuẩn YOLOv5
- **Full Training Pipeline** — Hỗ trợ warmup, cosine LR schedule, AMP, gradient clipping, checkpoint resume
- **COCO-compatible** — Dataset loader tương thích định dạng YOLO (xywh normalized) và hỗ trợ COCO → YOLO conversion

---

## 🏗️ Kiến Trúc Mô Hình

```
Input (3×640×640)
    │
    ▼
┌─────────────────────────────┐
│         BACKBONE            │
│  Stem → Stage1 → Stage2    │
│  → Stage3 → Stage4 → SPPF  │
│                             │
│  Output: P3(128), P4(256),  │
│          P5(512)            │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│       NECK (PAN-FPN)        │
│  Top-down: P5 → P4 → P3    │
│  Bottom-up: N3 → N4 → N5   │
│                             │
│  Output: N3(128), N4(256),  │
│          N5(512)            │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│       DETECT HEAD           │
│  3× Conv2d(1×1) → reshape  │
│  Output per scale:          │
│  [B, 3, H, W, nc+5]        │
└─────────────────────────────┘
```

### Các Module Chính

| Module | File | Mô tả |
|--------|------|--------|
| `ConvBNAct` | `models/common.py` | Conv2d + BatchNorm + SiLU |
| `Bottleneck` | `models/common.py` | Residual bottleneck block |
| `C3` | `models/common.py` | CSP Bottleneck với 3 convolutions |
| `SPPF` | `models/common.py` | Spatial Pyramid Pooling — Fast |
| `YOLOBackbone` | `models/backbone.py` | 4-stage backbone, output P3/P4/P5 |
| `YOLOPAN` | `models/neck.py` | FPN + PAN neck cho multi-scale fusion |
| `DetectHead` | `models/head.py` | Anchor-based detection head, 3 scales |
| `YoloLoss` | `loss/loss.py` | Box IoU loss + BCE objectness + BCE classification |

---

## 📁 Cấu Trúc Dự Án

```
yolov5_from_scratch/
├── models/
│   ├── common.py          # ConvBNAct, C3, Bottleneck, SPPF
│   ├── backbone.py        # YOLOBackbone (CSP-Darknet variant)
│   ├── neck.py            # YOLOPAN (FPN + PAN)
│   ├── head.py            # DetectHead (anchor-based, 3 scales)
│   └── yolo.py            # YOLOv5FromScratch — mô hình chính
├── loss/
│   └── loss.py            # YoloLoss (box + obj + cls)
├── data/
│   ├── dataset.py         # YOLODataset, letterbox, augmentation, dataloader
│   ├── debug_coco_labels.py
│   └── debug_dataset_flow.py
├── utils/
│   ├── train.py           # Training loop đầy đủ
│   └── val.py             # Validation / evaluation
├── tools/
│   ├── convert_coco_to_yolo.py   # Chuyển đổi COCO JSON → YOLO format
│   ├── check_dataset.py          # Kiểm tra tính hợp lệ của dataset
│   ├── visualize_dataset_output.py
│   ├── visualize_labels.py
│   ├── test_dataset.py
│   ├── test_loss.py
│   ├── test_model.py
│   ├── test_model_with_data.py
│   └── train_one_step.py         # Debug: chạy 1 training step
└── .gitignore
```

---

## 🚀 Bắt Đầu

### Yêu Cầu

- Python ≥ 3.8
- PyTorch ≥ 1.10
- OpenCV (`opencv-python`)
- NumPy
- PyYAML

```bash
pip install torch torchvision opencv-python numpy pyyaml
```

### Chuẩn Bị Dataset

Dự án sử dụng **định dạng YOLO** tiêu chuẩn. Cấu trúc thư mục dataset:

```
datasets/
└── coco2017/
    ├── dataset.yaml
    ├── images/
    │   ├── train2017/
    │   └── val2017/
    └── labels/
        ├── train2017/
        └── val2017/
```

**File `dataset.yaml`** ví dụ:

```yaml
path: .
train: images/train2017
val: images/val2017

nc: 80
names:
  0: person
  1: bicycle
  2: car
  # ... (80 classes)
```

**Chuyển đổi từ COCO format:**

```bash
python tools/convert_coco_to_yolo.py
```

---

## 🏋️ Training

```bash
python utils/train.py \
    --data datasets/coco2017/dataset.yaml \
    --epochs 100 \
    --batch-size 16 \
    --img-size 640 \
    --device cuda \
    --amp \
    --val \
    --val-interval 5 \
    --save-period 10 \
    --project runs/train \
    --name exp
```

### Các Tham Số Quan Trọng

| Tham số | Mặc định | Mô tả |
|---------|----------|--------|
| `--data` | `datasets/coco2017/dataset.yaml` | Đường dẫn file config dataset |
| `--epochs` | `100` | Số epoch training |
| `--batch-size` | `16` | Batch size |
| `--img-size` | `640` | Kích thước ảnh đầu vào |
| `--optimizer` | `SGD` | Optimizer (`SGD`, `Adam`, `AdamW`) |
| `--lr` | `0.01` | Learning rate ban đầu |
| `--lrf` | `0.01` | Hệ số LR cuối (cosine schedule) |
| `--warmup-epochs` | `3.0` | Số epoch warmup |
| `--amp` | `false` | Bật Automatic Mixed Precision |
| `--clip-grad` | `10.0` | Max gradient norm |
| `--val` | `false` | Chạy validation mỗi epoch |
| `--resume` | `""` | Đường dẫn checkpoint để resume |
| `--single-cls` | `false` | Gộp tất cả class thành 1 |
| `--cache-labels` | `false` | Cache labels lên disk |
| `--cache-images` | `false` | Cache images vào RAM |
| `--anchor-t` | `6.0` | Ngưỡng anchor matching |

### Output

```
runs/train/exp/
├── weights/
│   ├── last.pt          # Checkpoint mới nhất
│   ├── best.pt          # Checkpoint có val loss thấp nhất
│   └── epoch_010.pt     # Checkpoint định kỳ
├── args.json            # Tham số training
└── history.json         # Lịch sử loss theo epoch
```

---

## 📊 Validation

```bash
python utils/val.py \
    --data datasets/coco2017/dataset.yaml \
    --weights runs/train/exp/weights/best.pt \
    --batch-size 32 \
    --device cuda \
    --amp \
    --save-json
```

---

## 🔧 Công Cụ Hỗ Trợ

| Script | Mục đích |
|--------|----------|
| `tools/convert_coco_to_yolo.py` | Chuyển đổi annotations COCO JSON sang định dạng YOLO txt |
| `tools/check_dataset.py` | Kiểm tra tính hợp lệ và thống kê dataset |
| `tools/visualize_labels.py` | Hiển thị labels trên ảnh để debug |
| `tools/visualize_dataset_output.py` | Hiển thị output của dataloader (sau augmentation) |
| `tools/test_model.py` | Test forward pass của model |
| `tools/test_model_with_data.py` | Test model với dữ liệu thật |
| `tools/test_loss.py` | Test tính toán loss function |
| `tools/test_dataset.py` | Test dataset loading |
| `tools/train_one_step.py` | Chạy 1 training step để debug |

---

## 📐 Chi Tiết Kỹ Thuật

### Anchors (mặc định COCO)

| Scale | Stride | Anchors (w×h pixels) |
|-------|--------|----------------------|
| P3 (Small) | 8 | (10,13), (16,30), (33,23) |
| P4 (Medium) | 16 | (30,61), (62,45), (59,119) |
| P5 (Large) | 32 | (116,90), (156,198), (373,326) |

### Loss Function

$$\mathcal{L} = \lambda_{box} \cdot \mathcal{L}_{box} + \lambda_{obj} \cdot \mathcal{L}_{obj} + \lambda_{cls} \cdot \mathcal{L}_{cls}$$

- **Box loss**: `1 - IoU` (giữa predicted và target boxes trong grid units)
- **Objectness loss**: `BCEWithLogitsLoss` (trên toàn bộ feature map)
- **Classification loss**: `BCEWithLogitsLoss` (chỉ tại positive positions)
- **Loss gains mặc định**: `box=0.05`, `obj=1.0`, `cls=0.5`

### Data Augmentation

- **Letterbox resize** — Giữ nguyên tỷ lệ, padding bằng giá trị (114, 114, 114)
- **HSV augmentation** — Biến đổi ngẫu nhiên Hue, Saturation, Value
- **Horizontal flip** — Lật ngang ảnh với xác suất 50%

---

## 🗺️ Lộ Trình Phát Triển

- [x] Backbone (CSP-Darknet variant)
- [x] Neck (FPN + PAN)
- [x] Anchor-based Detect Head
- [x] YoloLoss (box IoU + obj + cls)
- [x] Dataset loader (YOLO format, letterbox, augmentation)
- [x] Full training loop (warmup, cosine LR, AMP, checkpointing)
- [x] Validation pipeline
- [x] COCO → YOLO format converter
- [ ] mAP evaluation (COCO metric)
- [ ] NMS post-processing & inference script
- [ ] Export (ONNX / TorchScript)
- [ ] Mosaic augmentation
- [ ] CIoU / DIoU loss

---

## 📄 License

Dự án này được phát triển cho mục đích học tập và nghiên cứu cá nhân.

---

## 👤 Tác Giả

**Trần Anh Tuấn**

- GitHub: [@trantuan12](https://github.com/trantuan12)
