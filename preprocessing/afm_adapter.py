"""
AFM adapter stage:
1) frozen ProFusion ControlNet adapter
2) lightweight trainable alignment layer

This module provides inference-time wiring for Stage 0 in the AFM→MV-SAM3D pipeline.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from loguru import logger


def _natural_sort_key(path: Path):
    try:
        return (0, int(path.stem), path.stem)
    except ValueError:
        return (1, 0, path.stem)


def _list_top_level_images(scene_dir: Path) -> List[Path]:
    image_files: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        image_files.extend(scene_dir.glob(ext))
    return sorted(image_files, key=_natural_sort_key)


def _image_to_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor


def _tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().clamp(0.0, 1.0).cpu().squeeze(0).permute(1, 2, 0)
    arr = (tensor.numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


class AFMAlignmentLayer(nn.Module):
    """
    Small, trainable image alignment module (2-3 conv style).
    """

    def __init__(self, hidden_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual style to preserve AFM structure while shifting distribution.
        return (x + self.net(x)).clamp(0.0, 1.0)


class IdentityControlNetAdapter(nn.Module):
    """
    Fallback adapter used when frozen ControlNet weights are unavailable.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _extract_model_output(output) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (list, tuple)) and output:
        first = output[0]
        if torch.is_tensor(first):
            return first
    if isinstance(output, dict):
        for key in ("images", "sample", "output", "x"):
            if key in output and torch.is_tensor(output[key]):
                return output[key]
    raise ValueError("Unsupported ControlNet adapter output format")


def load_frozen_controlnet_adapter(
    checkpoint_path: Optional[Path],
    device: torch.device,
) -> nn.Module:
    """
    Load a frozen adapter module from torch checkpoint.

    Expected format:
    - torch serialized nn.Module
    - OR dict containing key 'module' with nn.Module
    """
    if checkpoint_path is None:
        logger.warning("No ControlNet adapter checkpoint provided; using identity adapter.")
        module = IdentityControlNetAdapter()
    else:
        payload = torch.load(checkpoint_path, map_location=device)
        if isinstance(payload, nn.Module):
            module = payload
        elif isinstance(payload, dict) and isinstance(payload.get("module"), nn.Module):
            module = payload["module"]
        else:
            raise ValueError(
                f"Cannot construct ControlNet adapter from checkpoint: {checkpoint_path}"
            )

    module = module.to(device).eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def load_alignment_layer(
    checkpoint_path: Optional[Path],
    device: torch.device,
    hidden_channels: int = 32,
) -> AFMAlignmentLayer:
    layer = AFMAlignmentLayer(hidden_channels=hidden_channels).to(device).eval()
    if checkpoint_path is None:
        logger.warning("No alignment checkpoint provided; using randomly initialized layer.")
        return layer

    payload = torch.load(checkpoint_path, map_location=device)
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    elif isinstance(payload, dict):
        state_dict = payload
    else:
        raise ValueError(f"Invalid alignment checkpoint format: {checkpoint_path}")

    layer.load_state_dict(state_dict, strict=True)
    return layer.eval()


class AFMAdapterInference:
    """
    Stage-0 inference wrapper.
    """

    def __init__(
        self,
        controlnet_adapter: nn.Module,
        alignment_layer: nn.Module,
        device: torch.device,
    ):
        self.controlnet_adapter = controlnet_adapter
        self.alignment_layer = alignment_layer
        self.device = device

    @torch.inference_mode()
    def adapt_image(self, image: Image.Image) -> Image.Image:
        tensor = _image_to_tensor(image.convert("RGB"), self.device)
        controlnet_out = _extract_model_output(self.controlnet_adapter(tensor))
        aligned = self.alignment_layer(controlnet_out)
        return _tensor_to_image(aligned)

    @torch.inference_mode()
    def adapt_scene(self, input_images: List[Path], output_dir: Path) -> List[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        written: List[Path] = []
        for idx, image_path in enumerate(input_images):
            image = Image.open(image_path).convert("RGB")
            out_img = self.adapt_image(image)
            out_path = output_dir / f"{idx}.png"
            out_img.save(out_path)
            written.append(out_path)
            logger.info(f"  Adapted {image_path.name} -> {out_path.name}")
        return written


def run_afm_adapter(
    scene_dir: Path,
    controlnet_checkpoint: Optional[Path] = None,
    alignment_checkpoint: Optional[Path] = None,
    archive_raw_inputs: bool = True,
    raw_archive_subdir: str = "raw_afm_inputs",
    device: Optional[str] = None,
) -> Dict:
    """
    Run AFM Stage 0 and write adapted images into scene_dir/images.

    To avoid being overwritten by downstream organize_images(), raw top-level
    images are archived after adaptation.
    """
    images_dir = scene_dir / "images"
    raw_files = _list_top_level_images(scene_dir)

    if not raw_files:
        existing = sorted(
            list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg")),
            key=_natural_sort_key,
        ) if images_dir.exists() else []
        if existing:
            logger.info("AFM adapter skipped: scene/images already exists and no raw inputs found.")
            return {
                "success": True,
                "already_processed": True,
                "num_images": len(existing),
                "images_dir": images_dir,
            }
        return {"success": False, "error": "No top-level raw AFM images found"}

    resolved_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"AFM adapter device: {resolved_device}")
    logger.info(f"AFM adapter input images: {len(raw_files)}")

    controlnet_adapter = load_frozen_controlnet_adapter(controlnet_checkpoint, resolved_device)
    alignment_layer = load_alignment_layer(alignment_checkpoint, resolved_device)
    pipeline = AFMAdapterInference(
        controlnet_adapter=controlnet_adapter,
        alignment_layer=alignment_layer,
        device=resolved_device,
    )

    written = pipeline.adapt_scene(raw_files, images_dir)

    archived = 0
    if archive_raw_inputs:
        archive_dir = scene_dir / raw_archive_subdir
        archive_dir.mkdir(parents=True, exist_ok=True)
        for path in raw_files:
            target = archive_dir / path.name
            shutil.move(str(path), str(target))
            archived += 1
        logger.info(f"Archived {archived} raw inputs to: {archive_dir}")

    logger.success(f"✓ AFM adapter completed: {len(written)} image(s) written to {images_dir}")
    return {
        "success": True,
        "already_processed": False,
        "num_images": len(written),
        "images_dir": images_dir,
        "archived_raw_inputs": archived,
    }
