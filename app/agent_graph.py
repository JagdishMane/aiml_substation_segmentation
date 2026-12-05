from typing import Literal, TypedDict
from langgraph.graph import START, END, StateGraph
from validation_tools import validate_image_and_mask
from llm_service import (
    ExplanationServiceError,
    generate_evidence_explanation,
)
EQUIPMENT_CLASS_NAMES = {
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
}
VALID_SOURCES = {"ground_truth", "model_prediction"}
VALID_SCENARIOS = {"reliable", "uncertain"}
VALID_PRIORITIES = {"LOW", "MODERATE", "HIGH"}
class UncertaintyEvidence(TypedDict, total=False):
    priority: Literal["LOW", "MODERATE", "HIGH"]
    verification_required: bool
    no_predicted_equipment: bool
    severity_score: float
    flagged_regions: int
    flagged_omissions: int
class InspectionState(TypedDict, total=False):
    image_identifier: str
    source: str
    image_path: str
    mask_path: str
    equipment_classes: list[str]
    uncertainty_scenario: str
    is_simulated: bool
    # The uncertainty module supplies these results after inference.
    uncertainty_evidence: UncertaintyEvidence
    priority: str
    verification_required: bool
    abstention_required: bool
    validation_evidence: dict
    validation_findings: list[str]
    mask_dimensions_match: bool | None
    mask_palette_valid: bool | None
    request_llm_explanation: bool
    llm_performance: dict
    llm_status: str
    llm_explanation: str
    escalation_reason: str
    decision: str
    review_status: str
    requires_human_review: bool
    inspection_report: str
    error_message: str
def validate_inspection_input(
    inspection_state: InspectionState,
) -> dict:
    """
    Check the input before allowing the graph to use its evidence.
    """
    try:
        image_identifier = inspection_state.get("image_identifier")
        source = inspection_state.get("source")
        equipment_classes = inspection_state.get("equipment_classes")
        is_simulated = inspection_state.get("is_simulated")
        if not isinstance(image_identifier, str) or not image_identifier.strip():
            raise ValueError("A valid image identifier is required.")
        if source not in VALID_SOURCES:
            raise ValueError(f"Unsupported inspection source: {source!r}")
        if not isinstance(is_simulated, bool):
            raise ValueError("is_simulated must be a Boolean value.")
        if not isinstance(equipment_classes, list):
            raise ValueError("equipment_classes must be a list.")
        if not all(isinstance(name, str) for name in equipment_classes):
            raise ValueError("Equipment class names must be strings.")
        unknown_classes = set(equipment_classes) - EQUIPMENT_CLASS_NAMES
        if unknown_classes:
            raise ValueError(
                "Unrecognized equipment classes: "
                + ", ".join(sorted(unknown_classes))
            )
        if source == "ground_truth" and not is_simulated:
            raise ValueError(
                "Ground truth cannot provide actual model uncertainty."
            )
        if not isinstance(
            inspection_state.get("request_llm_explanation", False), bool
        ):
            raise ValueError("request_llm_explanation must be Boolean.")
        for check_name in (
            "mask_dimensions_match",
            "mask_palette_valid",
        ):
            check_result = inspection_state.get(check_name)
            if check_result is not None and not isinstance(check_result, bool):
                raise ValueError(f"{check_name} must be Boolean or None.")
        return {
            "decision": "ready_for_routing",
            "validation_findings": ["Inspection input validated."],
            "validation_evidence": {},
            "requires_human_review": False,
            "review_status": "not_requested",
            "llm_performance": {},
            "llm_status": "not_requested",
            "llm_explanation": "",
            "escalation_reason": "",
            "abstention_required": False,
            "verification_required": False,
            "priority": "",
            "error_message": "",
        }
    except (ValueError, TypeError) as error:
        return {
            "decision": "input_validation_failed",
            "validation_findings": ["Inspection input validation failed."],
            "validation_evidence": {},
            "requires_human_review": True,
            "abstention_required": True,
            "llm_status": "skipped_invalid_evidence",
            "llm_explanation": "",
            "review_status": "pending_human_review",
            "error_message": str(error),
        }
def assess_uncertainty(
    inspection_state: InspectionState,
) -> dict:
    """
    Use the uncertainty assessment supplied by the caller.
    """
    findings = list(inspection_state.get("validation_findings", []))
    try:
        # Keep the existing demonstration available without model inference.
        if inspection_state["is_simulated"]:
            scenario = inspection_state.get("uncertainty_scenario")
            if scenario not in VALID_SCENARIOS:
                raise ValueError("Invalid simulated uncertainty scenario.")
            verification_required = scenario == "uncertain"
            priority = "HIGH" if verification_required else "LOW"
            no_equipment = not inspection_state["equipment_classes"]
            findings.append(
                "Simulated uncertainty scenario selected."
            )
        else:
            evidence = inspection_state.get("uncertainty_evidence")
            # Actual predictions should never fall back to simulated values
            if not isinstance(evidence, dict):
                raise ValueError("Model uncertainty evidence is missing.")
            priority = evidence.get("priority")
            verification_required = evidence.get("verification_required")
            no_equipment = evidence.get("no_predicted_equipment")
            if priority not in VALID_PRIORITIES:
                raise ValueError("Unsupported uncertainty priority.")
            if not isinstance(verification_required, bool):
                raise ValueError("Invalid verification requirement.")
            if not isinstance(no_equipment, bool):
                raise ValueError("Invalid equipment absence indicator.")
            if no_equipment != (not inspection_state["equipment_classes"]):
                raise ValueError(
                    "Equipment predictions and uncertainty evidence disagree."
                )
            if no_equipment and (
                priority != "HIGH" or not verification_required
            ):
                raise ValueError(
                    "An empty equipment prediction requires abstention."
                )
            if verification_required != (priority != "LOW"):
                raise ValueError(
                    "Priority and verification requirement disagree."
                )
            findings.append(
                "Model uncertainty assessment received from the uncertainty module."
            )
        # An empty prediction must not be reported as a reliable inspection.
        if no_equipment:
            priority = "HIGH"
            verification_required = True
            findings.append(
                "No equipment was predicted. Automatic interpretation is withheld."
            )
        # Known data inconsistencies must not bypass local checks.
        if any(
            inspection_state.get(check_name) is False
            for check_name in (
                "mask_dimensions_match",
                "mask_palette_valid",
            )
        ):
            verification_required = True
            findings.append("A supplied data consistency check failed.")
        findings.append(f"Uncertainty priority: {priority}.")
        return {
            "priority": priority,
            "verification_required": verification_required,
            "abstention_required": no_equipment,
            "uncertainty_scenario": (
                "uncertain" if verification_required else "reliable"
            ),
            "requires_human_review": verification_required,
            "decision": (
                "verification_required"
                if verification_required
                else "reliable_route"
            ),
            "validation_findings": findings,
        }
    except (ValueError, TypeError, KeyError) as error:
        findings.append("Uncertainty evidence could not be validated.")
        return {
            "decision": "uncertainty_assessment_failed",
            "priority": "UNKNOWN",
            "verification_required": True,
            "abstention_required": True,
            "requires_human_review": True,
            "validation_findings": findings,
            "llm_status": "skipped_invalid_evidence",
            "error_message": str(error),
        }
def determine_inspection_route(
    inspection_state: InspectionState,
) -> Literal["local_validation", "flag_human_review", "generate_report"]:
    """Route the inspection using the assessment already available."""
    if inspection_state.get("decision") in {
        "input_validation_failed",
        "uncertainty_assessment_failed",
    }:
        return "flag_human_review"
    if inspection_state.get("verification_required", True):
        return "local_validation"
    return "generate_report"

def perform_local_validation(
    inspection_state: InspectionState,
) -> dict:
    """
    Check the image and mask without claiming visual correctness.
    """
    findings = list(inspection_state.get("validation_findings", []))
    try:
        image_path = inspection_state.get("image_path")
        mask_path = inspection_state.get("mask_path")
        if not image_path or not mask_path:
            raise ValueError("Local validation requires image and mask paths.")
        evidence = validate_image_and_mask(
            image_path=image_path,
            mask_path=mask_path,
            expected_equipment_classes=inspection_state["equipment_classes"],
        )
        if not isinstance(evidence, dict):
            raise ValueError("Invalid local validation evidence.")
        validation_checks = {
            "Image readable": evidence["image_readable"],
            "Mask readable": evidence["mask_readable"],
            "Image mask dimensions match": evidence["dimensions_match"],
            "Mask palette valid": evidence["palette_valid"],
            "Equipment classes match": evidence["equipment_classes_match"],
        }
        for check_name, check_result in validation_checks.items():
            if check_result is True:
                findings.append(f"PASS: {check_name}")
            elif check_result is False:
                findings.append(f"FAIL: {check_name}")
            else:
                findings.append(f"NOT CHECKED: {check_name}")
        for issue in evidence.get("issues", []):
            findings.append(f"ISSUE: {issue}")
        validation_passed = (
            evidence.get("validation_passed") is True
            and all(
                result is True
                for result in validation_checks.values()
            )
        )
        # Do not allow incomplete checks to qualify for an explanation.
        evidence = {
            **evidence,
            "validation_passed": validation_passed,
        }
        if validation_passed:
            findings.append(
                "Image and mask checks passed. Visual uncertainty remains unresolved."
            )
        else:
            findings.append(
                "Local consistency checks failed or were incomplete."
            )
        return {
            "decision": (
                "review_required"
                if validation_passed
                else "local_validation_failed"
            ),
            "validation_evidence": evidence,
            "validation_findings": findings,
            "mask_dimensions_match": evidence["dimensions_match"],
            "mask_palette_valid": evidence["palette_valid"],
            "requires_human_review": True,
            "error_message": (
                "" if validation_passed
                else "Local validation did not pass."
            ),
        }
    except Exception as error:
        findings.append("Local validation could not be completed.")
        return {
            "decision": "local_validation_failed",
            "validation_evidence": {},
            "validation_findings": findings,
            "requires_human_review": True,
            "abstention_required": True,
            "error_message": f"Local validation error: {type(error).__name__}",
        }
def assess_escalation_requirement(
    inspection_state: InspectionState,
) -> dict:
    """
    Determine whether an optional explanation can be requested.
    """
    evidence = inspection_state.get("validation_evidence") or {}
    if evidence.get("validation_passed") is not True:
        return {
            "llm_status": "skipped_invalid_evidence",
            "escalation_reason": (
                "Local evidence validation failed or was incomplete."
            ),
        }
    if inspection_state.get("abstention_required", False):
        return {
            "llm_status": "skipped_abstention",
            "escalation_reason": (
                "The inspection requires abstention and human review."
            ),
        }
    if not inspection_state.get("request_llm_explanation", False):
        return {
            "llm_status": "not_requested",
            "escalation_reason": (
                "Visual uncertainty remains. No explanation was requested."
            ),
        }
    return {
        "llm_status": "eligible",
        "escalation_reason": (
            "Local checks passed and an explanation was explicitly requested."
        ),
    }
def select_escalation_route(
    inspection_state: InspectionState,
) -> Literal["llm_explanation", "flag_human_review"]:
    if inspection_state.get("llm_status") == "eligible":
        return "llm_explanation"
    return "flag_human_review"
def generate_optional_llm_explanation(
    inspection_state: InspectionState,
) -> dict:
    """
    Explain available evidence without approving the prediction.
    """
    performance = {}
    try:
        evidence = inspection_state.get("validation_evidence") or {}
        if not inspection_state.get("request_llm_explanation", False):
            return {
                "llm_status": "not_requested",
                "llm_explanation": "",
            }
        if (
            evidence.get("validation_passed") is not True
            or inspection_state.get("llm_status") != "eligible"
            or inspection_state.get("abstention_required", False)
        ):
            return {
                "llm_status": "skipped_invalid_evidence",
                "llm_explanation": "",
            }
        # Pass the observed evidence, not the policy or model internals.
        explanation_input = {
            "image_identifier": inspection_state["image_identifier"],
            "source": inspection_state["source"],
            "is_simulated": inspection_state["is_simulated"],
            "equipment_classes": inspection_state["equipment_classes"],
            "uncertainty_scenario": inspection_state["uncertainty_scenario"],
            "priority": inspection_state["priority"],
            "uncertainty_evidence": inspection_state.get(
                "uncertainty_evidence", {}
            ),
            "local_validation": {
                "dimensions_match": evidence.get("dimensions_match"),
                "palette_valid": evidence.get("palette_valid"),
                "equipment_classes_match": evidence.get(
                    "equipment_classes_match"
                ),
                "validation_passed": evidence.get("validation_passed"),
            },
            "requires_human_review": True,
        }
        explanation = generate_evidence_explanation(explanation_input, metrics=performance)
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("The explanation service returned no content.")
        return {
            "llm_status": "completed",
            "llm_performance": performance,
            "llm_explanation": explanation,
        }
    except ExplanationServiceError as error:
        return {
            "llm_status": "failed",
            "llm_performance": performance,
            "llm_explanation": "",
            "escalation_reason": (
                f"Optional explanation unavailable: {error}. "
                "Human review remains required."
            ),
        }
    except Exception as error:
        return {
            "llm_status": "failed",
            "llm_performance": performance,
            "llm_explanation": "",
            "escalation_reason": (
                f"Explanation failed: {type(error).__name__}. "
                "Human review remains required."
            ),
        }
def flag_human_review(
    inspection_state: InspectionState,
) -> dict:
    """
    Record the review requirement without claiming review completion.
    """
    findings = list(inspection_state.get("validation_findings", []))
    findings.append(
        "Human review is required because the inspection remains unresolved."
    )
    if inspection_state.get("abstention_required", False):
        findings.append("Automatic interpretation has been withheld.")
    decision = inspection_state.get("decision", "review_required")
    if decision == "verification_required":
        decision = "review_required"
    return {
        "decision": decision,
        "requires_human_review": True,
        "review_status": "pending_human_review",
        "validation_findings": findings,
    }
def generate_inspection_report(
    inspection_state: InspectionState,
) -> dict:
    """
    Build a report directly from the graph state.
    """
    try:
        decision = inspection_state.get("decision", "unknown")
        priority = inspection_state.get("priority") or "UNKNOWN"
        is_simulated = inspection_state.get("is_simulated", False)
        equipment_classes = inspection_state.get("equipment_classes", [])
        findings = inspection_state.get("validation_findings", [])
        evidence = inspection_state.get("uncertainty_evidence") or {}
        if not isinstance(equipment_classes, list):
            equipment_classes = []
        review_required = (
            inspection_state.get("requires_human_review", True)
            or decision != "reliable_route"
        )
        report_lines = [
            "Substation Inspection Report",
            f"Image: {inspection_state.get('image_identifier', 'Unknown')}",
            f"Source: {inspection_state.get('source', 'Unknown')}",
            f"Simulated routing: {is_simulated}",
            f"Decision: {decision}",
            f"Priority: {priority}",
            "",
            "Equipment Classes",
        ]
        if equipment_classes:
            report_lines.extend(
                f"- {name}"
                for name in sorted(set(equipment_classes))
            )
        else:
            report_lines.append("- No equipment classes reported.")
        if not is_simulated and isinstance(evidence, dict):
            report_lines.extend(["", "Uncertainty Assessment"])
            for field_name, display_name in (
                ("severity_score", "Severity score"),
                ("flagged_regions", "Flagged equipment regions"),
                ("flagged_omissions", "Potential omission flags"),
            ):
                if field_name in evidence:
                    report_lines.append(
                        f"{display_name}: {evidence[field_name]}"
                    )
        report_lines.extend(["", "Validation Findings"])
        report_lines.extend(f"- {finding}" for finding in findings)
        if inspection_state.get("error_message"):
            report_lines.append(
                f"Error: {inspection_state['error_message']}"
            )
        validation_evidence = inspection_state.get(
            "validation_evidence"
        ) or {}
        if validation_evidence:
            report_lines.extend([
                "",
                "Local Validation Evidence",
                f"Image readable: {validation_evidence.get('image_readable')}",
                f"Mask readable: {validation_evidence.get('mask_readable')}",
                f"Dimensions match: {validation_evidence.get('dimensions_match')}",
                f"Palette valid: {validation_evidence.get('palette_valid')}",
                f"Equipment classes match: "
                f"{validation_evidence.get('equipment_classes_match')}",
                f"Foreground pixels: "
                f"{validation_evidence.get('foreground_pixel_count')}",
            ])
        report_lines.extend([
            "",
            "Conditional Escalation",
            f"LLM requested: "
            f"{inspection_state.get('request_llm_explanation', False)}",
            f"LLM status: "
            f"{inspection_state.get('llm_status', 'not_requested')}",
            f"Review status: "
            f"{inspection_state.get('review_status', 'not_requested')}",
            f"Reason: "
            f"{inspection_state.get('escalation_reason') or 'None'}",
        ])
        if inspection_state.get("llm_explanation"):
            report_lines.extend([
                "",
                "Optional LLM Explanation",
                inspection_state["llm_explanation"],
            ])
        if inspection_state.get("abstention_required", False):
            conclusion = (
                "Automatic interpretation withheld. Human review is required."
            )
        elif review_required:
            conclusion = (
                "Uncertainty remains unresolved. Further assessment is required."
            )
        elif is_simulated:
            conclusion = (
                "The simulated reliable route was selected."
            )
        else:
            conclusion = (
                "No verification requirement was reported by the uncertainty module. "
                "The prediction remains subject to model limitations."
            )
        report_lines.extend([
            "",
            "Conclusion",
            conclusion,
            f"Human review required: {review_required}",
            "",
            "Limitations",
            "Local consistency checks do not establish visual prediction correctness.",
            "Potential omission flags do not confirm equipment presence.",
            "LLM explanations do not establish prediction correctness.",
            "No equipment condition or operational safety determination is provided.",
        ])
        return {
            "decision": decision,
            "requires_human_review": review_required,
            "inspection_report": "\n".join(report_lines),
        }
    except Exception:
        return {
            "decision": "report_generation_failed",
            "requires_human_review": True,
            "review_status": "pending_human_review",
            "error_message": "Inspection report generation failed.",
            "inspection_report": (
                "Inspection report could not be generated. "
                "Manual review is required."
            ),
        }
def route_validated_input(
    inspection_state: InspectionState,
) -> Literal["assess_uncertainty", "flag_human_review"]:
    if inspection_state.get("decision") == "input_validation_failed":
        return "flag_human_review"
    return "assess_uncertainty"
def build_inspection_graph():
    """
    Connect the inspection steps and their conditional routes.
    """
    workflow = StateGraph(InspectionState)
    workflow.add_node("validate_input", validate_inspection_input)
    workflow.add_node("assess_uncertainty", assess_uncertainty)
    workflow.add_node("local_validation", perform_local_validation)
    workflow.add_node("assess_escalation", assess_escalation_requirement)
    workflow.add_node(
        "generate_llm_explanation",
        generate_optional_llm_explanation,
    )
    workflow.add_node("flag_human_review", flag_human_review)
    workflow.add_node("generate_report", generate_inspection_report)
    workflow.add_edge(START, "validate_input")
    workflow.add_conditional_edges(
        "validate_input",
        route_validated_input,
        {
            "assess_uncertainty": "assess_uncertainty",
            "flag_human_review": "flag_human_review",
        },
    )
    workflow.add_conditional_edges(
        "assess_uncertainty",
        determine_inspection_route,
        {
            "local_validation": "local_validation",
            "flag_human_review": "flag_human_review",
            "generate_report": "generate_report",
        },
    )
    workflow.add_edge("local_validation", "assess_escalation")
    workflow.add_conditional_edges(
        "assess_escalation",
        select_escalation_route,
        {
            "llm_explanation": "generate_llm_explanation",
            "flag_human_review": "flag_human_review",
        },
    )
    # An explanation cannot remove the human review requirement.
    workflow.add_edge(
        "generate_llm_explanation",
        "flag_human_review",
    )
    workflow.add_edge("flag_human_review", "generate_report")
    workflow.add_edge("generate_report", END)
    return workflow.compile()
# Reuse the compiled graph across Streamlit inspection requests.
inspection_graph = build_inspection_graph()
def run_inspection(inspection_data: dict) -> InspectionState:
    """
    Execute an inspection using the supplied prediction and evidence.
    """
    if not isinstance(inspection_data, dict):
        raise TypeError("inspection_data must be a dictionary.")
    try:
        return inspection_graph.invoke(inspection_data)
    except Exception as error:
        raise RuntimeError(
            "Inspection graph execution failed. "
            "Do not treat the inspection as verified."
        ) from error