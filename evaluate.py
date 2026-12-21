from ultralytics import YOLO
from pathlib import Path
import torch


ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "runs" / "trails" / "weights" / "best.pt"

DATASET_PATH = ROOT / "dataset" / "data.yaml"


def main():

    model = YOLO(str(MODEL_PATH))

    device = 0 if torch.cuda.is_available() else "cpu"

    metrics = model.val(
        data=str(DATASET_PATH),
        split="val",
        imgsz=640,
        batch=8,
        device=device,
        workers=2,
        plots=True,
        project=str(ROOT / "evaluation"),
        name="metrics"
    )

    print("\n----- MODEL PERFORMANCE -----")

    print(f"Precision: {metrics.box.mp:.2%}")

    print(f"Recall: {metrics.box.mr:.2%}")

    print(f"mAP@50: {metrics.box.map50:.2%}")

    print(f"mAP@50-95: {metrics.box.map:.2%}")

    print("\n----- INFERENCE SPEED -----")

    print(
        f"Inference time: "
        f"{metrics.speed['inference']:.2f} ms/image"
    )


if __name__ == "__main__":
    main()