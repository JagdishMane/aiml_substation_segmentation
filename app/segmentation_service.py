import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIRECTORY = PROJECT_ROOT / "artifacts" / "models"
class SegmentationService:
    """
    Load the selected model once and reuse it for inspection requests.
    """
    def __init__(self, model_path=MODEL_DIRECTORY / "best.pt",
                 metadata_path=MODEL_DIRECTORY / "selected_segmentation_model.json",
                 device=None):
        import segmentation_models_pytorch as smp
        self.metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        self.class_names = self.metadata["class_names"]
        self.num_classes = int(self.metadata["num_classes"])
        self.height, self.width = self.metadata["input_resolution"]
        if (self.metadata["architecture"] != "U-Net ResNet34"
                or self.metadata["preprocessing"] != "stretch"
                or len(self.class_names) != self.num_classes
                or self.class_names[0] != "Background"):
            raise ValueError("Metadata does not describe the supported U-Net configuration.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.mean = torch.tensor(self.metadata["normalization_mean"], dtype=torch.float32,
                                 device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.metadata["normalization_std"], dtype=torch.float32,
                                device=self.device).view(1, 3, 1, 1)
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or not (self.std > 0).all():
            raise ValueError("Invalid image normalization parameters.")
        self.model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                              in_channels=3, classes=self.num_classes)
        # Our training checkpoint also contains optimizer and RNG states.
        # Only load a checkpoint obtained from the trusted training run.
        checkpoint = torch.load(Path(model_path), map_location="cpu", weights_only=False)
        if int(checkpoint["epoch"]) != int(self.metadata["checkpoint_epoch"]):
            raise ValueError("Checkpoint epoch does not match the selected model metadata.")
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).float().eval().requires_grad_(False)
        del checkpoint
    @torch.inference_mode()
    def predict(self, image_path, output_directory):
        """
        Return native model logits and an image/mask pair for local checks.
        """
        image_path = Path(image_path)
        with Image.open(image_path) as source:
            # Match the stretch preprocessing used in training and evaluation.
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = image.resize((self.width, self.height), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        inputs = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(self.device)
        inputs = (inputs - self.mean) / self.std
        logits = self.model(inputs)[0].float()
        if tuple(logits.shape) != (self.num_classes, self.height, self.width):
            raise ValueError("Unexpected segmentation output shape.")
        if not torch.isfinite(logits).all():
            raise ValueError("Segmentation returned non finite logits.")
        prediction = logits.argmax(dim=0).cpu().numpy().astype(np.uint8)
        equipment_classes = [self.class_names[int(class_id)]
                             for class_id in np.unique(prediction) if class_id != 0]
        # Save the actual inference image beside its native prediction mask.
        # This avoids resizing the mask or changing the uncertainty candidates.
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        inspection_directory = Path(tempfile.mkdtemp(prefix="inspection_", dir=output_directory))
        aligned_image_path = inspection_directory / "image.png"
        mask_path = inspection_directory / "prediction.png"
        image.save(aligned_image_path)
        Image.fromarray(prediction).save(mask_path)
        return {
            "image_identifier": image_path.stem,
            "original_image_path": str(image_path),
            "image_path": str(aligned_image_path),
            "mask_path": str(mask_path),
            "equipment_classes": equipment_classes,
            "logits": logits.cpu(),
        }