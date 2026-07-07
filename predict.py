from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import zoom

from rmu_net.config import TrainConfig
from rmu_net.models.rmu_net import RMUNet
from rmu_net.train import get_device


def predict_volume(checkpoint: Path, nifti_paths: list[Path], output_dir: Path, image_size: int = 224) -> Path:
    device = get_device("cpu")
    model = RMUNet(in_channels=4, num_classes=4).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    arrays = [np.asarray(nib.load(str(p)).dataobj, dtype=np.float32) for p in nifti_paths]
    volume = np.stack(arrays, axis=0)
    depth = volume.shape[1]
    pred_volume = np.zeros((depth, volume.shape[2], volume.shape[3]), dtype=np.int64)

    for z in range(depth):
        slice_2d = volume[:, z]
        resized = []
        for c in range(4):
            resized.append(
                zoom(slice_2d[c], (image_size / slice_2d.shape[0], image_size / slice_2d.shape[1]), order=1)
            )
        image = np.stack(resized, axis=0).astype(np.float32)
        for c in range(4):
            ch = image[c]
            lo, hi = np.percentile(ch, 1), np.percentile(ch, 99)
            if hi > lo:
                image[c] = np.clip((ch - lo) / (hi - lo), 0, 1)
        tensor = torch.from_numpy(image).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(tensor).argmax(dim=1).squeeze(0).cpu().numpy()
        pred_volume[z] = zoom(
            pred,
            (volume.shape[2] / image_size, volume.shape[3] / image_size),
            order=0,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "prediction.nii.gz"
    ref = nib.load(str(nifti_paths[0]))
    nib.save(nib.Nifti1Image(pred_volume.astype(np.int16), ref.affine, ref.header), str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict brain tumor segmentation with RMU-Net")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/rmu_net_best.pt"))
    parser.add_argument("--flair", type=Path, required=True)
    parser.add_argument("--t1", type=Path, required=True)
    parser.add_argument("--t1ce", type=Path, required=True)
    parser.add_argument("--t2", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    args = parser.parse_args()

    out = predict_volume(
        args.checkpoint,
        [args.flair, args.t1, args.t1ce, args.t2],
        args.output_dir,
    )
    print(f"Saved prediction to {out}")


if __name__ == "__main__":
    main()
