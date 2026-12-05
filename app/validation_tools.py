from pathlib import Path
import cv2
import numpy as np
EQUIPMENT_CLASS_NAMES = [
    "Background",
    "Open blade disconnect switch",
    "Closed blade disconnect switch",
    "Open tandem disconnect switch",
    "Closed tandem disconnect switch",
    "Breaker",
    "Fuse disconnect switch",
    "Glass disc insulator",
    "Porcelain pin insulator",
    "Muffle",
    "Lightning arrester",
    "Recloser",
    "Power transformer",
    "Current transformer",
    "Potential transformer",
    "Tripolar disconnect switch",
]
# Colors used by the original dataset mask converter.
ORIGINAL_CLASS_PALETTE = [
    (0, 0, 0),
    (162, 0, 255),
    (97, 16, 162),
    (81, 162, 0),
    (48, 97, 165),
    (121, 121, 121),
    (255, 97, 178),
    (154, 32, 121),
    (255, 255, 125),
    (162, 243, 162),
    (143, 211, 255),
    (40, 0, 186),
    (255, 182, 0),
    (138, 138, 0),
    (162, 48, 0),
    (162, 0, 96),
]
def encode_bgr_color(blue, green, red):
    """
    Represent a BGR pixel as a single integer.
    """
    return (
        (np.uint32(blue) << 16)
        | (np.uint32(green) << 8)
        | np.uint32(red)
    )
def create_palette_lookup():
    """
    Map the original mask colors to equipment class IDs.
    """
    if len(EQUIPMENT_CLASS_NAMES) != len(ORIGINAL_CLASS_PALETTE):
        raise ValueError("Class names and palette sizes differ.")
    color_lookup = {}
    for class_index, original_color in enumerate(ORIGINAL_CLASS_PALETTE):
        # Preserve the channel order used by the original converter.
        decoded_bgr = original_color[::-1]
        encoded_color = int(encode_bgr_color(*decoded_bgr))
        if encoded_color in color_lookup:
            raise ValueError("Duplicate mask palette color detected.")
        color_lookup[encoded_color] = class_index
    return color_lookup
CLASS_COLOR_LOOKUP = create_palette_lookup()
def count_mask_classes(segmentation_mask):
    """
    Read class IDs from either an indexed or a color mask.
    """
    number_of_classes = len(EQUIPMENT_CLASS_NAMES)
    class_pixel_counts = np.zeros(number_of_classes, dtype=np.int64)
    unknown_pixel_count = 0
    # Model predictions can be stored directly as class IDs.
    if segmentation_mask.ndim == 2:
        if not np.issubdtype(segmentation_mask.dtype, np.integer):
            raise ValueError("Class ID masks must contain integer values.")
        mask_format = "class_id"
        class_ids, pixel_counts = np.unique(
            segmentation_mask,
            return_counts=True,
        )
        for class_id, pixel_count in zip(class_ids, pixel_counts):
            class_id = int(class_id)
            if 0 <= class_id < number_of_classes:
                class_pixel_counts[class_id] = int(pixel_count)
            else:
                unknown_pixel_count += int(pixel_count)
    # Original dataset masks use the documented color palette.
    elif (
        segmentation_mask.ndim == 3
        and segmentation_mask.shape[2] == 3
        and segmentation_mask.dtype == np.uint8
    ):
        mask_format = "color_palette"
        encoded_mask = encode_bgr_color(
            segmentation_mask[:, :, 0],
            segmentation_mask[:, :, 1],
            segmentation_mask[:, :, 2],
        )
        unique_colors, pixel_counts = np.unique(
            encoded_mask,
            return_counts=True,
        )
        for color_code, pixel_count in zip(unique_colors, pixel_counts):
            class_id = CLASS_COLOR_LOOKUP.get(int(color_code))
            if class_id is None:
                unknown_pixel_count += int(pixel_count)
            else:
                class_pixel_counts[class_id] += int(pixel_count)
    else:
        raise ValueError(
            "Expected a single channel integer class ID mask "
            "or a three channel uint8 color mask."
        )
    # Every pixel should belong to a known class or an invalid value.
    accounted_pixels = (
        int(class_pixel_counts.sum()) + unknown_pixel_count
    )
    if accounted_pixels != segmentation_mask.shape[0] * segmentation_mask.shape[1]:
        raise ValueError("Mask pixel accounting failed.")
    return class_pixel_counts, unknown_pixel_count, mask_format
def validate_image_and_mask(
    image_path,
    mask_path,
    expected_equipment_classes=None,
):
    """
    Check image and mask consistency without assessing visual correctness.
    """
    validation_result = {
        "image_readable": False,
        "mask_readable": False,
        "dimensions_match": False,
        "palette_valid": False,
        "equipment_classes_match": None,
        "annotated_equipment_classes": [],
        "mask_equipment_classes": [],
        "foreground_pixel_count": 0,
        "unknown_color_pixel_count": 0,
        "unknown_class_id_pixel_count": 0,
        "invalid_mask_pixel_count": 0,
        "mask_format": None,
        "image_dimensions": None,
        "mask_dimensions": None,
        "validation_passed": False,
        "issues": [],
    }
    try:
        image_file = Path(image_path)
        mask_file = Path(mask_path)
        if not image_file.is_file():
            raise FileNotFoundError(
                f"Image file not found: {image_file}"
            )
        if not mask_file.is_file():
            raise FileNotFoundError(
                f"Mask file not found: {mask_file}"
            )
        # Retain the EXIF aware image decoding used in the original checks.
        decoded_image = cv2.imread(
            str(image_file),
            cv2.IMREAD_COLOR,
        )
        if decoded_image is None:
            raise ValueError("Image cannot be decoded.")
        validation_result["image_readable"] = True
        segmentation_mask = cv2.imread(
            str(mask_file),
            cv2.IMREAD_UNCHANGED,
        )
        if segmentation_mask is None:
            raise ValueError("Segmentation mask cannot be decoded.")
        validation_result["mask_readable"] = True
        image_dimensions = decoded_image.shape[:2]
        mask_dimensions = segmentation_mask.shape[:2]
        validation_result["image_dimensions"] = list(image_dimensions)
        validation_result["mask_dimensions"] = list(mask_dimensions)
        dimensions_match = image_dimensions == mask_dimensions
        validation_result["dimensions_match"] = dimensions_match
        # Resizing here could hide a mistake in the segmentation module.
        if not dimensions_match:
            validation_result["issues"].append(
                "Image and mask dimensions do not match "
                "after image decoding."
            )
        class_pixel_counts, invalid_pixels, mask_format = count_mask_classes(
            segmentation_mask
        )
        validation_result["mask_format"] = mask_format
        validation_result["invalid_mask_pixel_count"] = invalid_pixels
        # Keeping the original palette flag for compatibility with LangGraph.
        validation_result["palette_valid"] = invalid_pixels == 0
        if mask_format == "color_palette":
            validation_result["unknown_color_pixel_count"] = invalid_pixels
        else:
            validation_result["unknown_class_id_pixel_count"] = invalid_pixels
        if invalid_pixels:
            validation_result["issues"].append(
                f"Mask contains {invalid_pixels:,} pixels "
                "with unrecognized colors or class IDs."
            )
        foreground_pixel_count = int(class_pixel_counts[1:].sum())
        validation_result["foreground_pixel_count"] = foreground_pixel_count
        mask_equipment_classes = [
            EQUIPMENT_CLASS_NAMES[class_id]
            for class_id in range(1, len(EQUIPMENT_CLASS_NAMES))
            if class_pixel_counts[class_id] > 0
        ]
        validation_result["mask_equipment_classes"] = mask_equipment_classes
        # Retaining the old result key for the existing demonstration tests.
        validation_result["annotated_equipment_classes"] = mask_equipment_classes
        if expected_equipment_classes is not None:
            if not isinstance(expected_equipment_classes, list):
                raise TypeError(
                    "expected_equipment_classes must be a list."
                )
            if not all(
                isinstance(name, str)
                for name in expected_equipment_classes
            ):
                raise TypeError(
                    "Equipment class names must be strings."
                )
            expected_classes = set(expected_equipment_classes)
            observed_classes = set(mask_equipment_classes)
            validation_result["equipment_classes_match"] = (
                expected_classes == observed_classes
            )
            missing_classes = sorted(observed_classes - expected_classes)
            unsupported_classes = sorted(expected_classes - observed_classes)
            if missing_classes:
                validation_result["issues"].append(
                    "Classes missing from supplied equipment list: "
                    + ", ".join(missing_classes)
                )
            if unsupported_classes:
                validation_result["issues"].append(
                    "Supplied classes absent from the mask: "
                    + ", ".join(unsupported_classes)
                )
        # An empty mask can be structurally valid. LangGraph handles abstention.
        validation_result["validation_passed"] = (
            validation_result["image_readable"]
            and validation_result["mask_readable"]
            and validation_result["dimensions_match"]
            and validation_result["palette_valid"]
            and validation_result["equipment_classes_match"] is not False
        )
        return validation_result
    except (OSError, ValueError, TypeError, cv2.error) as error:
        validation_result["issues"].append(str(error))
        validation_result["validation_passed"] = False
        return validation_result
    except Exception as error:
        validation_result["issues"].append(
            f"Unexpected validation failure: {type(error).__name__}"
        )
        validation_result["validation_passed"] = False
        return validation_result
