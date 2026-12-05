import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
PROJECT_ROOT = Path(__file__).resolve().parent
POLICY_PATH = PROJECT_ROOT / "artifacts" / "uncertainty" / "deployment_policy_frozen.json"
FROZEN_POLICY_SHA256 = "13d401e9341f678dad2b83b744fef61bc3b53b71935ae00783bfcfc086acf8bf"
class UncertaintyService:
    """
    Loads and verifies the frozen uncertainty policy, 
    checks that its settings match the model metadata, and stores the thresholds, 
    temperatures, and other parameters needed to assess prediction uncertainty.
    """
    def __init__(self, model_metadata, policy_path=POLICY_PATH):
        policy_bytes = Path(policy_path).read_bytes()
        self.policy_sha256 = hashlib.sha256(policy_bytes).hexdigest()
        if self.policy_sha256 != FROZEN_POLICY_SHA256:
            raise ValueError("Frozen policy integrity check failed.")
        policy = json.loads(policy_bytes)
        if (policy["schema_version"] != "hierarchical_verification_v1"
                or policy["policy_frozen"] is not True
                or policy["allow_test_threshold_optimization"] is not False):
            raise ValueError("Unsupported or unfrozen uncertainty policy.")
        base = policy["original_deployment_policy"]
        # The original Colab paths are provenance, not local file locations.
        for key in ("experiment", "checkpoint_epoch", "input_resolution", "preprocessing",
                    "num_classes", "class_names", "ignore_index", "normalization_mean",
                    "normalization_std"):
            if model_metadata[key] != base[key]:
                raise ValueError(f"Model and uncertainty policy disagree on {key}.")
        self.num_classes = base["num_classes"]
        self.class_names = base["class_names"]
        self.resolution = tuple(base["input_resolution"])
        self.global_temperature = float(base["global_temperature"])
        self.equipment_temperatures = torch.tensor(base["equipment_temperatures"], dtype=torch.float32)
        self.connectivity = base["region_connectivity"]
        self.region_threshold = float(policy["region_threshold"])
        self.omission_threshold = float(policy["omission_threshold"])
        self.priority_threshold = float(policy["selected_priority_threshold"])
        self.feature_order = policy["region_feature_order"]
        self.feature_weights = np.asarray(policy["region_feature_weights"], dtype=np.float64)
        self.references = {name: np.asarray(values, dtype=np.float64)
                           for name, values in policy["feature_reference_distributions"].items()}
    def _percentile(self, name, value):
        """
        Calculates the percentile of a given value against its reference distribution 
        and returns it as a float. Returns 0.0 if the value is zero or negative, 
        or if no reference data is available.
        """
        reference = self.references[name]
        if value <= 0 or not len(reference):
            return 0.0
        return float(np.searchsorted(reference, value, side="right") / len(reference))

    def _region_records(self, prediction, original_confidence, global_confidence,
                        calibrated_confidence):
        """
        Identifies connected regions in the predicted segmentation mask and calculates their area, 
        bounding box, and average confidence scores. It also assigns an uncertainty score 
        and flags regions that need verification. 
        Returns a list of dictionaries containing the details of each detected region.
        """
        records = []
        for class_id in range(1, self.num_classes):
            class_mask = (prediction == class_id).astype(np.uint8)
            if not class_mask.any():
                continue
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                class_mask, connectivity=self.connectivity)
            flat_labels = labels.ravel()
            sums = [np.bincount(flat_labels, weights=confidence.ravel(), minlength=count)
                    for confidence in (original_confidence, global_confidence, calibrated_confidence)]
            for region_id in range(1, count):
                area = int(stats[region_id, cv2.CC_STAT_AREA])
                original_mean, global_mean, calibrated_mean = [float(total[region_id] / area) for total in sums]
                score = 1.0 - original_mean
                records.append({
                    "class_id": class_id,
                    "equipment_class": self.class_names[class_id],
                    "region_id": region_id,
                    "area_pixels": area,
                    "bounding_box_xywh": [int(value) for value in stats[region_id, :4]],
                    "original_mean_confidence": original_mean,
                    "global_mean_confidence": global_mean,
                    "calibrated_mean_confidence": calibrated_mean,
                    "uncertainty_score": score,
                    "verification_flag": bool(score >= self.region_threshold),
                })
        if sum(record["area_pixels"] for record in records) != int((prediction > 0).sum()):
            raise RuntimeError("Predicted region pixel accounting failed.")
        return records

    def _routing(self, regions, omissions):
        """
        Calculates the overall uncertainty and severity of the detected regions and possible omissions. 
        Based on the predefined thresholds, it determines whether manual verification is needed 
        and assigns a priority level of LOW, MODERATE, or HIGH. 
        Returns a dictionary containing the calculated scores, region and omission counts, verification status, and assigned priority.
        """
        region_scores = np.asarray([r["uncertainty_score"] for r in regions], dtype=np.float64)
        region_areas = np.asarray([r["area_pixels"] for r in regions], dtype=np.float64)
        omission_scores = np.asarray([r["uncertainty_score"] for r in omissions], dtype=np.float64)
        region_flags = region_scores >= self.region_threshold
        omission_flags = omission_scores >= self.omission_threshold
        features = {
            "max_region": float(region_scores.max()) if len(region_scores) else 0.0,
            "top3_region": float(np.sort(region_scores)[-3:].mean()) if len(region_scores) else 0.0,
            "flagged_region_fraction": float(region_flags.mean()) if len(region_flags) else 0.0,
            "flagged_area_fraction": float(region_areas[region_flags].sum() / region_areas.sum()) if len(region_areas) else 0.0,
            "max_omission": float(omission_scores.max()) if len(omission_scores) else 0.0,
        }
        region_severity = float(np.asarray([self._percentile(name, features[name])
                                            for name in self.feature_order]) @ self.feature_weights)
        omission_severity = self._percentile("max_omission", features["max_omission"])
        severity_score = max(region_severity, omission_severity)
        no_equipment = not regions
        verification_required = bool(region_flags.any() or omission_flags.any() or no_equipment)
        if no_equipment or (verification_required and severity_score >= self.priority_threshold):
            priority = "HIGH"
        elif verification_required:
            priority = "MODERATE"
        else:
            priority = "LOW"
        return {
            **features,
            "region_count": len(regions),
            "omission_count": len(omissions),
            "flagged_regions": int(region_flags.sum()),
            "flagged_omissions": int(omission_flags.sum()),
            "region_severity": region_severity,
            "omission_severity": omission_severity,
            "severity_score": severity_score,
            "priority": priority,
            "verification_required": verification_required,
            "no_predicted_equipment": no_equipment,
            "high_priority": priority == "HIGH",
        }

    @torch.inference_mode()
    def assess(self, logits):
        """
        Evaluates the model's predictions to identify uncertain regions and potentially missed equipment 
        without requiring ground truth labels. 
        It calculates confidence maps using the original and calibrated probabilities, 
        checks for missing equipment classes, and determines the verification priority.

        Returns a dictionary containing uncertainty evidence, detected region candidates, 
        possible omission candidates, and the original, globally calibrated, and 
        calibrated confidence maps.
        """
        logits = torch.as_tensor(logits).detach().float()
        if tuple(logits.shape) != (self.num_classes, *self.resolution):
            raise ValueError("Logits do not match the frozen policy resolution or classes.")
        if not torch.isfinite(logits).all():
            raise ValueError("Uncertainty assessment requires finite logits.")
        prediction = logits.argmax(dim=0)
        original_probabilities = torch.softmax(logits, dim=0)
        global_probabilities = torch.softmax(logits / self.global_temperature, dim=0)
        temperatures = self.equipment_temperatures.to(logits.device)[prediction]
        # One temperature scales the entire class vector at each pixel.
        calibrated_probabilities = torch.softmax(logits / temperatures.unsqueeze(0), dim=0)
        if not torch.equal(calibrated_probabilities.argmax(dim=0), prediction):
            raise ValueError("Calibration changed a predicted class.")
        if not torch.equal(global_probabilities.argmax(dim=0), prediction):
            raise ValueError("Global calibration changed a predicted class.")
        prediction_array = prediction.cpu().numpy()
        regions = self._region_records(
            prediction_array,
            original_probabilities.max(dim=0).values.cpu().numpy(),
            global_probabilities.max(dim=0).values.cpu().numpy(),
            calibrated_probabilities.max(dim=0).values.cpu().numpy(),
        )
        present_classes = set(np.unique(prediction_array).tolist())
        omissions = []
        original_array = original_probabilities.cpu().numpy()
        for class_id in range(1, self.num_classes):
            if class_id in present_classes:
                continue
            # Match the supplied frozen policy test implementation: raw mean
            # residual probability for classes absent from the prediction.
            score = float(original_array[class_id].mean(dtype=np.float64))
            omissions.append({
                "class_id": class_id,
                "equipment_class": self.class_names[class_id],
                "uncertainty_score": score,
                "verification_flag": bool(score >= self.omission_threshold),
            })
        # Routing uses original probabilities, not calibrated confidence.
        evidence = self._routing(regions, omissions)
        evidence["policy_sha256"] = self.policy_sha256
        return {
            "uncertainty_evidence": evidence,
            "region_candidates": regions,
            "omission_candidates": omissions,
            "original_confidence_map": original_probabilities.max(dim=0).values.cpu().numpy(),
            "global_confidence_map": global_probabilities.max(dim=0).values.cpu().numpy(),
            "calibrated_confidence_map": calibrated_probabilities.max(dim=0).values.cpu().numpy(),
        }
