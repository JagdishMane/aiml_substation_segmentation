from io import BytesIO
from pathlib import Path
import hashlib
import os
import sqlite3
import tempfile
from threading import Lock
from datetime import datetime, timezone
from uuid import uuid4
from time import perf_counter
from performance_tracker import record_event, read_events
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from agent_graph import run_inspection
from segmentation_service import SegmentationService
from uncertainty_service import UncertaintyService
from validation_tools import validate_image_and_mask
from auth import (
    AuthenticationError, authenticate, current_user, initialize_auth_database,
    logout, create_user, list_users, set_user_active, list_audit_events,
    write_audit_event,
)
st.set_page_config(
    page_title="Intelligent Substation Inspection",
    page_icon="",# Add an icon or change this
    layout="wide",
)
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "substation-semantic-dataset"
IMAGE_DIRECTORY = DATASET_ROOT / "images"
MASK_DIRECTORY = DATASET_ROOT / "15_masks"
REVIEW_DATABASE = PROJECT_ROOT / "human_reviews.sqlite3"
CLASS_NAMES = [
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
# Colors specified in the original dataset converter. Pillow returns RGB pixels.
ANNOTATION_RGB_PALETTE = np.asarray(
    [
        (0, 0, 0), (162, 0, 255), (97, 16, 162), (81, 162, 0),
        (48, 97, 165), (121, 121, 121), (255, 97, 178),
        (154, 32, 121), (255, 255, 125), (162, 243, 162),
        (143, 211, 255), (40, 0, 186), (255, 182, 0),
        (138, 138, 0), (162, 48, 0), (162, 0, 96),
    ],
    dtype=np.uint8,
)
@st.cache_data(show_spinner=False)
def load_dataset_index():
    """
    Find JPEGs with matching ground truth masks and do not alter source files
    and returns a list of dictionaries containing each image's filename, image path, 
    and corresponding mask path. Returns an empty list if either directory is missing.
    """
    if not IMAGE_DIRECTORY.is_dir() or not MASK_DIRECTORY.is_dir():
        return []
    records = []
    for image_path in sorted(IMAGE_DIRECTORY.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        mask_path = MASK_DIRECTORY / f"{image_path.stem}.png"
        if mask_path.is_file():
            records.append({
                "name": image_path.name,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
            })
    return records

@st.cache_data(show_spinner=False, max_entries=3)
def load_image_and_mask(image_path: str, mask_path: str):
    """
    Loads an image and its corresponding mask, applies EXIF orientation 
    correction to the image, and converts both to RGB arrays. 
    Checks that their dimensions match and returns the image and mask as NumPy arrays.
    """
    with Image.open(image_path) as source_image:
        image_rgb = np.asarray(
            ImageOps.exif_transpose(source_image).convert("RGB")
        ).copy()
    with Image.open(mask_path) as source_mask:
        mask_rgb = np.asarray(source_mask.convert("RGB")).copy()

    if image_rgb.shape[:2] != mask_rgb.shape[:2]:
        raise ValueError("Image and mask dimensions disagree after EXIF handling.")
    return image_rgb, mask_rgb

def decode_annotation_mask(mask_rgb: np.ndarray) -> np.ndarray:
    """
    Converts the RGB annotation mask into class IDs using the predefined color palette. 
    Checks for any colors that do not match the palette and raises an error if unknown 
    colors are found. Returns a NumPy array containing the class ID for each pixel.
    """
    class_map = np.full(mask_rgb.shape[:2], 255, dtype=np.uint8)
    for class_index, palette_color in enumerate(ANNOTATION_RGB_PALETTE):
        matches = np.all(mask_rgb == palette_color, axis=2)
        class_map[matches] = class_index
    unknown_count = int(np.count_nonzero(class_map == 255))
    if unknown_count:
        raise ValueError(f"Annotation contains {unknown_count:,} unknown-color pixels.")
    return class_map

def create_annotation_overlay(
    image_rgb: np.ndarray, class_map: np.ndarray, opacity: float
) -> np.ndarray:
    """
    Creates a blended overlay of the annotation colors on the original image, 
    highlighting foreground regions while keeping the background unchanged and 
    returns the resulting image as a NumPy array.
    """
    foreground = class_map > 0
    annotation_colors = ANNOTATION_RGB_PALETTE[class_map]
    result = image_rgb.copy()
    result[foreground] = (
        (1 - opacity) * image_rgb[foreground].astype(np.float32)
        + opacity * annotation_colors[foreground].astype(np.float32)
    ).astype(np.uint8)
    return result

def summarize_equipment(class_map: np.ndarray) -> pd.DataFrame:
    """
    Count annotation pixels, not individual equipment instances.
    """
    class_pixel_counts = np.bincount(class_map.ravel(), minlength=len(CLASS_NAMES))
    return pd.DataFrame(
        [
            {
                "Equipment Class": CLASS_NAMES[class_id],
                "Annotated Pixels": int(class_pixel_counts[class_id]),
                "Image Coverage (%)": round(
                    100 * int(class_pixel_counts[class_id]) / class_map.size, 3
                ),
            }
            for class_id in range(1, len(CLASS_NAMES))
            if class_pixel_counts[class_id] > 0
        ],
        columns=["Equipment Class", "Annotated Pixels", "Image Coverage (%)"],
    )
def get_sha256_from_file(image_path: str) -> str:
    """
    Calculates the SHA-256 hash of a file by reading it in smaller chunks, 
    making it suitable for large images and returns the file's hash as a hexadecimal string.
    ."""
    digest = hashlib.sha256()
    with open(image_path, "rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def resolve_uploaded_dataset_record(uploaded_file, records):
    """Accept a ground truth mask only for a byte identical dataset image.
    Check matching filenames first to avoid hashing all 1,660 large JPEGs.
    An uploaded image with no matching filename is still previewable but
    cannot be validated as a dataset annotated inspection.
    """
    uploaded_digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    for record in records:
        if record["name"].casefold() != uploaded_file.name.casefold():
            continue
        if get_sha256_from_file(record["image_path"]) == uploaded_digest:
            return record
    return None

def initialize_review_database():
    """
    Create a small local audit table without changing source dataset files.
    """
    with sqlite3.connect(REVIEW_DATABASE, timeout=10) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS human_reviews (
                inspection_run_id TEXT PRIMARY KEY,
                image_identifier TEXT NOT NULL,
                image_sha256 TEXT NOT NULL,
                scenario TEXT NOT NULL,
                graph_decision TEXT NOT NULL,
                reviewer_label TEXT NOT NULL,
                reviewer_assessment TEXT NOT NULL,
                reviewer_notes TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL
            )
        """)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(human_reviews)")}
        if "reviewer_user_id" not in columns:
            connection.execute("ALTER TABLE human_reviews ADD COLUMN reviewer_user_id INTEGER")
        if "reviewer_username" not in columns:
            connection.execute("ALTER TABLE human_reviews ADD COLUMN reviewer_username TEXT")

def get_recorded_review(inspection_run_id: str):
    """
    Return the review for this inspection run, if one has been recorded.
    """
    with sqlite3.connect(REVIEW_DATABASE, timeout=10) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM human_reviews WHERE inspection_run_id = ?",
            (inspection_run_id,),
        ).fetchone()
        return dict(row) if row is not None else None
def record_human_review(
    inspection_run_id: str,
    image_identifier: str,
    image_sha256: str,
    scenario: str,
    graph_decision: str,
    reviewer_user_id: int,
    reviewer_username: str,
    reviewer_assessment: str,
    reviewer_notes: str,
):
    """
    Persist a review once but do not overwrite prior reviewer evidence.
    """
    if not isinstance(reviewer_user_id, int) or not reviewer_username.strip() or not reviewer_notes.strip():
        raise ValueError("An authenticated reviewer and review notes are required.")
    if reviewer_assessment not in {
        "Annotation appears consistent (not a safety clearance)",
        "Prediction appears consistent (not a safety clearance)",
        "Further engineering assessment needed",
        "Insufficient evidence to assess",
    }:
        raise ValueError("Unsupported review assessment.")
    if not inspection_run_id or not image_sha256:
        raise ValueError("Missing inspection identity; cannot save review.")
    with sqlite3.connect(REVIEW_DATABASE, timeout=10) as connection:
        connection.execute(
            """INSERT INTO human_reviews (
                inspection_run_id, image_identifier, image_sha256, scenario,
                graph_decision, reviewer_label, reviewer_assessment,
                reviewer_notes, recorded_at_utc, reviewer_user_id, reviewer_username
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                inspection_run_id, image_identifier, image_sha256,
                scenario, graph_decision, reviewer_username,
                reviewer_assessment, reviewer_notes.strip(),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                reviewer_user_id, reviewer_username,
            ),
        )

def append_review_to_report(graph_report: str, review_record):
    """
    Adds the recorded human review details to the report without changing the original LangGraph decision. 
    Includes the inspection ID, reviewer's identity, assessment, notes, and timestamp. 
    Returns the updated report, or the original report if no review record is provided.
    """
    if not review_record:
        return graph_report
    return "\n".join([
        graph_report,
        "", "HUMAN REVIEW RECORD (SEPARATE FROM LANGGRAPH DECISION)",
        f"Inspection run ID: {review_record['inspection_run_id']}",
        f"Recorded at (UTC): {review_record['recorded_at_utc']}",
        f"Reviewer: {review_record['reviewer_username'] or review_record['reviewer_label']}",
        f"Identity source: {'authenticated local account' if review_record['reviewer_user_id'] is not None else 'legacy self-reported label'}",
        f"Assessment: {review_record['reviewer_assessment']}",
        f"Reviewer notes: {review_record['reviewer_notes']}",
        "Review entry recorded locally. Prior legacy entries may have self-reported identities.",
        "This record is not equipment safety clearance or model validation.",
    ])

def clear_previous_inspection(context_identifier: str):
    """
    Clears the previous inspection results whenever the selected image or inspection 
    context changes, ensuring that results from an earlier inspection are not displayed 
    for a different inspection.
    """
    if st.session_state.get("inspection_context") != context_identifier:
        st.session_state.inspection_context = context_identifier
        st.session_state.inspection_result = None
        st.session_state.inspection_run_id = None
        st.session_state.model_inspection = None
def log_performance(stage, **values):
    """
    Records a performance event for the currently loggeduser. 
    If logging fails, it displays a warning without interrupting the application.
    """
    try:
        record_event(stage, user_id=authenticated_account['user_id'], **values)
    except (sqlite3.Error, OSError, ValueError) as error:
        st.warning(f"Performance logging failed: {error}")

def run_graph_with_feedback(inspection_input: dict, new_inspection: bool = False):
    """
    Runs the LangGraph inspection workflow and stores the result in the session state. 
    Tracks the execution time, records performance details, and logs the inspection 
    in the audit log. If the workflow fails, it displays an error and records the f
    ailure details. Also keeps the inspection run ID consistent across Streamlit reruns 
    unless a new inspection is started.
    """
    if new_inspection or not st.session_state.get("inspection_run_id"):
        st.session_state.inspection_run_id = str(uuid4())
    run_id = st.session_state.inspection_run_id
    assessment = st.session_state.get("model_inspection") or {}
    start = perf_counter()
    result = None
    error_type = None
    try:
        with st.spinner("Executing LangGraph inspection workflow..."):
            result = run_inspection(inspection_input)
        st.session_state.inspection_result = result
    except Exception as error:
        error_type = type(error).__name__
        st.session_state.inspection_result = None
        st.error(f"LangGraph inspection failed: {error}")
    finally:
        elapsed = perf_counter() - start
        outcome = result or {}
        api = outcome.get("llm_performance") or {}
        log_performance(
            "graph", inspection_run_id=run_id,
            assessment_id=assessment.get("assessment_id"),
            image_sha256=image_digest,
            image_identifier=inspection_input.get("image_identifier"),
            is_simulated=inspection_input.get("is_simulated"),
            status="completed" if result is not None and not outcome.get("error_message") else "failed",
            priority=outcome.get("priority"), decision=outcome.get("decision"),
            human_review_required=outcome.get("requires_human_review"),
            llm_requested=inspection_input.get("request_llm_explanation", False),
            llm_status=outcome.get("llm_status"), graph_seconds=elapsed,
            api_attempted=api.get("api_attempted", False) if result is not None else None,
            api_status=api.get("api_status"), model=api.get("model"),
            error_code=api.get("error_code"), error_type=api.get("error_type") or error_type,
            llm_latency_seconds=api.get("llm_latency_seconds"),
            input_tokens=api.get("input_tokens"), output_tokens=api.get("output_tokens"),
            thinking_tokens=api.get("thinking_tokens"), total_tokens=api.get("total_tokens"),
            policy_sha256=(inspection_input.get("uncertainty_evidence") or {}).get("policy_sha256"),
        )
    if result is not None:
        try:
            write_audit_event(authenticated_account["user_id"], "inspection_executed",
                              str(inspection_input.get("image_identifier", "unknown")),
                              f"run={run_id};decision={result.get('decision')};priority={result.get('priority')};llm_status={result.get('llm_status')}")
        except (AuthenticationError, sqlite3.Error) as error:
            st.warning(f"Inspection completed, but audit logging failed: {error}")

def authentication_gate() -> dict:
    """
    Ensures that users sign in with an active local account before accessing the inspection application. 
    Handles the login process, checks the user's session, displays their account details and role 
    and provides a logout option. 
    Returns the authenticated user's account details.
    """
    try:
        initialize_auth_database()
        account = current_user(st.session_state.get("auth_session_token"))
    except (sqlite3.Error, OSError) as error:
        st.error(f"Authentication database unavailable: {error}")
        st.stop()
    if account is None:
        st.session_state.pop("auth_session_token", None)
        st.title("Substation Inspection — Sign in")
        st.caption("Local prototype accounts. An administrator must be created using `python auth.py setup-admin`.")
        with st.form("sign_in_form", clear_on_submit=True):
            username = st.text_input("Username", max_chars=40)
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary")
        if submitted:
            try:
                st.session_state.auth_session_token = authenticate(username, password)
                for key in ("inspection_context", "inspection_result", "inspection_run_id", "model_inspection"):
                    st.session_state.pop(key, None)
            except (AuthenticationError, sqlite3.Error) as error:
                st.error(str(error) if isinstance(error, AuthenticationError) else "Sign-in unavailable.")
            else:
                st.rerun()
        st.stop()
    with st.sidebar:
        st.write(f"**Signed in:** {account['username']}")
        st.caption(f"Access role: {account['role']}")
        if st.button("Log out", key="logout_button"):
            try:
                logout(st.session_state.get("auth_session_token"))
            except sqlite3.Error:
                st.warning("Could not record the logout event.")
            # Clear user specific image and report state before the next login.
            for key in ("auth_session_token", "inspection_context", "inspection_result", "inspection_run_id", "model_inspection"):
                st.session_state.pop(key, None)
            st.rerun()
        st.divider()
    return account

authenticated_account = authentication_gate()

def display_admin_panel(account: dict):
    """
    Permit administrators to manage local accounts and inspect audit events.
    """
    if account["role"] != "admin":
        return
    with st.sidebar.expander("Administration", expanded=False):
        with st.form("create_local_account", clear_on_submit=True):
            st.write("Create user")
            new_username = st.text_input("New username", max_chars=40)
            new_password = st.text_input("Temporary password", type="password")
            new_role = st.selectbox("Role", ["reviewer", "viewer", "admin"])
            create_submitted = st.form_submit_button("Create account")
        if create_submitted:
            try:
                create_user(account["user_id"], new_username, new_password, new_role)
            except (AuthenticationError, sqlite3.Error) as error:
                st.error(f"User not created: {error}")
            else:
                st.success("Account created. Provide the password securely to the user.")
        try:
            users = list_users(account["user_id"])
            st.dataframe(pd.DataFrame(users), hide_index=True)
            choices = {f"{item['username']} ({item['role']})": item for item in users}
            if choices:
                selected_label = st.selectbox("Choose account", list(choices))
                selected_user = choices[selected_label]
                target_active = bool(selected_user["active"])
                if st.button("Deactivate" if target_active else "Reactivate", key="toggle_user_status"):
                    set_user_active(account["user_id"], selected_user["user_id"], not target_active)
                    st.rerun()
        except (AuthenticationError, sqlite3.Error) as error:
            st.error(f"User management unavailable: {error}")
        if st.checkbox("Show recent audit events"):
            try:
                st.dataframe(pd.DataFrame(list_audit_events(account["user_id"])), hide_index=True)
            except (AuthenticationError, sqlite3.Error) as error:
                st.error(f"Audit history unavailable: {error}")

display_admin_panel(authenticated_account)

@st.cache_resource(show_spinner=False)
def load_inspection_services():
    segmentation = SegmentationService()
    uncertainty = UncertaintyService(model_metadata=segmentation.metadata)
    return segmentation, uncertainty, Lock()

def prepare_model_inspection(image_bytes, filename):
    """
    Processes an uploaded image through the segmentation model and uncertainty assessment,
    recording the time taken at each stage. Validates the generated image and mask before 
    storing the results in memory. 
    Returns a dictionary containing the processed image, segmentation mask, 
    detected equipment classes, uncertainty assessment, and assessment ID.
    """
    assessment_id = str(uuid4())
    start = perf_counter()
    timing = {}
    result = None
    error_type = None
    try:
        segmentation, uncertainty, inference_lock = load_inspection_services()
        timing.update(model_experiment=segmentation.metadata.get("experiment"), device=str(segmentation.device))
        with tempfile.TemporaryDirectory(prefix="substation_") as directory:
            source_path = Path(directory) / (Path(filename).stem + ".img")
            source_path.write_bytes(image_bytes)
            with inference_lock:
                stage_start = perf_counter()
                try:
                    prediction = segmentation.predict(source_path, directory)
                finally:
                    timing["segmentation_seconds"] = perf_counter() - stage_start
                stage_start = perf_counter()
                try:
                    assessment = uncertainty.assess(prediction["logits"])
                finally:
                    timing["uncertainty_seconds"] = perf_counter() - stage_start
            with Image.open(prediction["image_path"]) as image:
                aligned_image = np.asarray(image.convert("RGB")).copy()
            with Image.open(prediction["mask_path"]) as mask:
                class_map = np.asarray(mask).copy()
            checks = validate_image_and_mask(prediction["image_path"], prediction["mask_path"], prediction["equipment_classes"])
            if checks.get("validation_passed") is not True:
                raise ValueError("Prediction files failed consistency checks: " + str(checks.get("issues")))
            result = {"image": aligned_image, "mask": class_map,
                      "equipment_classes": prediction["equipment_classes"],
                      "assessment": assessment, "assessment_id": assessment_id}
            return result
    except Exception as error:
        error_type = type(error).__name__
        raise
    finally:
        evidence = (result or {}).get("assessment", {}).get("uncertainty_evidence", {})
        log_performance("assessment", assessment_id=assessment_id,
                        image_sha256=hashlib.sha256(image_bytes).hexdigest(),
                        image_identifier=Path(filename).stem, is_simulated=False,
                        status="completed" if result is not None else "failed",
                        priority=evidence.get("priority"), policy_sha256=evidence.get("policy_sha256"),
                        assessment_seconds=perf_counter() - start, error_type=error_type, **timing)


def run_model_graph(model_result, filename, request_explanation=False, new_inspection=False):
    # Recreate the same image and mask for the graph without running U-Net again.
    with tempfile.TemporaryDirectory(prefix="inspection_pair_") as directory:
        image_path = Path(directory) / "image.png"
        mask_path = Path(directory) / "prediction.png"
        Image.fromarray(model_result["image"]).save(image_path)
        Image.fromarray(model_result["mask"]).save(mask_path)
        run_graph_with_feedback({
            "image_identifier": Path(filename).stem,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "source": "model_prediction",
            "equipment_classes": model_result["equipment_classes"],
            "is_simulated": False,
            "uncertainty_evidence": model_result["assessment"]["uncertainty_evidence"],
            "request_llm_explanation": request_explanation,
        }, new_inspection=new_inspection)
st.title("Intelligent Substation Inspection System")
st.caption("U-Net segmentation | Frozen uncertainty policy | LangGraph")
st.info("Predictions are not safety or equipment condition determinations. Local checks assess file consistency, not visual correctness.")
with st.sidebar:
    st.header("Inspection Workflow")
    st.write("Select image → Assess uncertainty → Run LangGraph → Review report")
    dataset_records = load_dataset_index()
    st.metric("Paired Dataset Images", len(dataset_records))
st.subheader("New Inspection")
demo_mode = st.radio("Inspection mode", ["Model prediction", "Ground truth demonstration"], horizontal=True) == "Ground truth demonstration"
source_mode = st.radio("Image source", ["Upload Image", "Select Dataset Image"], horizontal=True)
selected_record = None
image_bytes = None
image_rgb = None
filename = None
if source_mode == "Select Dataset Image":
    if dataset_records:
        record_lookup = {record["name"]: record for record in dataset_records}
        filename = st.selectbox("Choose a substation image", list(record_lookup))
        selected_record = record_lookup[filename]
        try:
            image_bytes = Path(selected_record["image_path"]).read_bytes()
        except OSError as error:
            st.error(f"Could not read dataset image: {error}")
    else:
        st.info("No paired dataset images found. You can still upload an image for model prediction.")
else:
    uploaded_file = st.file_uploader("Upload a substation image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        filename = uploaded_file.name
        image_bytes = uploaded_file.getvalue()
        if demo_mode:
            selected_record = resolve_uploaded_dataset_record(uploaded_file, dataset_records)

if image_bytes is not None:
    try:
        with Image.open(BytesIO(image_bytes)) as source_image:
            image_rgb = np.asarray(ImageOps.exif_transpose(source_image).convert("RGB")).copy()
    except (OSError, ValueError) as error:
        st.error(f"Could not decode image: {error}")

if image_rgb is not None:
    image_digest = hashlib.sha256(image_bytes).hexdigest()
    scenario_value = "model"
    if demo_mode:
        scenario_value = st.radio("Simulated uncertainty scenario", ["reliable", "uncertain"], horizontal=True)
    clear_previous_inspection(f"{authenticated_account['user_id']}:{demo_mode}:{filename}:{image_digest}:{scenario_value}")
    can_execute = authenticated_account["role"] in {"admin", "reviewer"}
    class_map = None
    display_image = image_rgb
    model_result = None
    if demo_mode:
        if selected_record:
            try:
                display_image, mask_rgb = load_image_and_mask(selected_record["image_path"], selected_record["mask_path"])
                class_map = decode_annotation_mask(mask_rgb)
            except (OSError, ValueError) as error:
                st.error(f"Could not read annotation: {error}")
        else:
            st.info("Demonstration mode requires a matching dataset annotation.")
    else:
        if st.button("Run Segmentation and Uncertainty", type="primary", disabled=not can_execute):
            st.session_state.model_inspection = None
            st.session_state.inspection_result = None
            st.session_state.inspection_run_id = None
            try:
                with st.spinner("Running U-Net and frozen uncertainty assessment..."):
                    st.session_state.model_inspection = prepare_model_inspection(image_bytes, filename)
            except Exception as error:
                st.error(f"Model assessment failed: {error}")
        model_result = st.session_state.get("model_inspection")
        if model_result:
            display_image = model_result["image"]
            class_map = model_result["mask"]
    left, right = st.columns(2)
    with left:
        st.markdown("#### Original image")
        st.image(image_rgb, use_container_width=True)
    with right:
        st.markdown("#### Ground truth segmentation" if demo_mode else "#### Predicted segmentation")
        if class_map is not None:
            opacity = st.slider("Overlay opacity", 0.1, 1.0, 0.55, 0.05)
            st.image(create_annotation_overlay(display_image, class_map, opacity), use_container_width=True)
            st.caption("Dataset annotation" if demo_mode else "Model prediction at native inference resolution")
        else:
            st.info("No segmentation available yet.")
    equipment_table = summarize_equipment(class_map) if class_map is not None else pd.DataFrame()
    if class_map is not None:
        if not demo_mode:
            equipment_table = equipment_table.rename(columns={"Annotated Pixels": "Predicted Pixels"})
        st.dataframe(equipment_table, hide_index=True, use_container_width=True)
    tab_uncertainty, tab_workflow, tab_human_review, tab_report = st.tabs(
        ["Uncertainty Assessment", "LangGraph Execution", "Human Review", "Inspection Report"]
    )
    with tab_uncertainty:
        if demo_mode:
            st.info(f"Simulated route: {scenario_value}. No model confidence is calculated.")
        elif model_result:
            assessment = model_result["assessment"]
            evidence = assessment["uncertainty_evidence"]
            a, b, c, d = st.columns(4)
            a.metric("Priority", evidence["priority"])
            b.metric("Severity score", f"{evidence['severity_score']:.4f}")
            c.metric("Flagged regions", evidence["flagged_regions"])
            d.metric("Potential omissions", evidence["flagged_omissions"])
            st.caption("Severity is a verification priority score, not a probability of equipment failure.")
            if evidence["no_predicted_equipment"]:
                st.warning("No equipment predicted. Mandatory abstention and human review.")
            elif evidence["verification_required"]:
                st.warning("Further verification or human review is required.")
            else:
                st.info("No verification flag was raised by the frozen policy.")
            a, b = st.columns(2)
            for column, field, label in [(a, "original_confidence_map", "Original confidence"), (b, "calibrated_confidence_map", "Calibrated confidence")]:
                with column:
                    st.image(np.clip(assessment[field] * 255, 0, 255).astype(np.uint8), caption=label, use_container_width=True)
            st.caption("Confidence maps: black = 0, white = 1. Confidence is not proof of correctness.")
            with st.expander("Region candidates"):
                st.dataframe(pd.DataFrame(assessment["region_candidates"]), hide_index=True)
            with st.expander("Potential omission candidates"):
                st.dataframe(pd.DataFrame(assessment["omission_candidates"]), hide_index=True)
        else:
            st.info("Run model assessment first.")

    def execute_graph(request_explanation=False, new_inspection=False):
        if not can_execute:
            return
        if demo_mode:
            run_graph_with_feedback({
                "image_identifier": Path(filename).stem,
                "image_path": selected_record["image_path"],
                "mask_path": selected_record["mask_path"],
                "source": "ground_truth",
                "equipment_classes": equipment_table["Equipment Class"].tolist(),
                "uncertainty_scenario": scenario_value,
                "is_simulated": True,
                "request_llm_explanation": request_explanation,
            }, new_inspection=new_inspection)
        else:
            run_model_graph(model_result, filename, request_explanation, new_inspection)

    with tab_workflow:
        if st.button("Run LangGraph Inspection", disabled=not can_execute or class_map is None):
            execute_graph(new_inspection=True)
        result = st.session_state.get("inspection_result")
        if result:
            st.write("**Decision:**", result.get("decision"))
            st.write("**Priority:**", result.get("priority"))
            st.write("**Human review:**", result.get("review_status"))
            st.write("**LLM status:**", result.get("llm_status"))
            if result.get("error_message"):
                st.error(result["error_message"])
            for finding in result.get("validation_findings", []):
                st.text(finding)
            evidence = result.get("validation_evidence") or {}
            eligible = (can_execute and class_map is not None and result.get("requires_human_review") is True
                        and evidence.get("validation_passed") is True and not result.get("abstention_required")
                        and result.get("llm_status") != "completed")
            if eligible:
                st.caption("An explicit request sends inspection metadata to the configured LLM API. It does not resolve visual uncertainty.")
                if os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_MODEL"):
                    if st.button("Request LLM Explanation"):
                        execute_graph(request_explanation=True)
                        st.rerun()
                else:
                    st.info("Configure GEMINI_API_KEY and GEMINI_MODEL to enable optional explanations.")
            if result.get("llm_explanation"):
                st.text(result["llm_explanation"])
            if result.get("llm_status") == "failed":
                st.error(result.get("escalation_reason", "Explanation failed."))
    with tab_human_review:
        st.markdown("#### Engineer / Reviewer Assessment")
        st.caption(
            "This records a human assessment of the available inspection evidence. "
            "It does not authenticate reviewer qualifications or certify equipment safety."
        )
        inspection_result = st.session_state.get("inspection_result")
        run_id = st.session_state.get("inspection_run_id")
        if not inspection_result or not run_id:
            st.info("Run an inspection before recording a review.")
        elif authenticated_account["role"] not in {"admin", "reviewer"}:
            st.info("Viewer access is read only. Only administrators or reviewers can record assessments.")
        elif not inspection_result.get("requires_human_review", False):
            st.success("This route was not flagged for human review.")
        else:
            st.warning(
                "LangGraph requires human review. Image and mask consistency checks "
                "cannot establish visual correctness or equipment condition."
            )
            st.write("**Graph decision:**", inspection_result.get("decision", "unknown"))
            st.write("**Image:**", filename)
            try:
                initialize_review_database()
                existing_review = get_recorded_review(run_id)
            except sqlite3.Error as error:
                existing_review = None
                st.error(f"Local review database unavailable: {error}")
            else:
                if existing_review:
                    st.success("A review has been recorded for this inspection run.")
                    st.write("**Reviewer:**", existing_review["reviewer_username"] or existing_review["reviewer_label"])
                    st.write("**Assessment:**", existing_review["reviewer_assessment"])
                    st.write("**Notes:**", existing_review["reviewer_notes"])
                    st.caption(f"Recorded at {existing_review['recorded_at_utc']} (UTC)")
                else:
                    with st.form("human_review_form", clear_on_submit=False):
                        st.write(f"**Authenticated reviewer:** {authenticated_account['username']}")
                        reviewer_assessment = st.selectbox(
                            "Assessment of available evidence",
                            [
                                "Further engineering assessment needed",
                                "Annotation appears consistent (not a safety clearance)" if demo_mode else "Prediction appears consistent (not a safety clearance)",
                                "Insufficient evidence to assess",
                            ],
                        )
                        reviewer_notes = st.text_area(
                            "Evidence reviewed and reasons for the assessment",
                            max_chars=4000,
                            height=130,
                            placeholder="Describe what was checked, limitations, and next actions.",
                        )
                        acknowledge = st.checkbox(
                            "I understand this does not constitute operational safety clearance."
                        )
                        submitted = st.form_submit_button("Save Human Review")
                    if submitted:
                        if not acknowledge:
                            st.error("Please acknowledge the review limitation.")
                        elif not reviewer_notes.strip():
                            st.error("Enter meaningful review notes.")
                        else:
                            try:
                                record_human_review(
                                    inspection_run_id=run_id,
                                    image_identifier=Path(filename).stem,
                                    image_sha256=image_digest,
                                    scenario=inspection_result.get("uncertainty_scenario", "unknown"),
                                    graph_decision=inspection_result.get("decision", "unknown"),
                                    reviewer_user_id=authenticated_account["user_id"],
                                    reviewer_username=authenticated_account["username"],
                                    reviewer_assessment=reviewer_assessment,
                                    reviewer_notes=reviewer_notes,
                                )
                            except (sqlite3.Error, ValueError, OSError) as error:
                                st.error(f"Could not save human review: {error}")
                            else:
                                try:
                                    write_audit_event(
                                        authenticated_account["user_id"], "review_saved", run_id,
                                        f"image={Path(filename).stem};assessment={reviewer_assessment}",
                                    )
                                except (AuthenticationError, sqlite3.Error) as audit_error:
                                    st.warning(f"Review saved, but audit logging failed: {audit_error}")
                                st.rerun()

    with tab_report:
        inspection_result = st.session_state.get("inspection_result")
        if inspection_result and inspection_result.get("inspection_report"):
            try:
                review_record = (
                    get_recorded_review(st.session_state["inspection_run_id"])
                    if st.session_state.get("inspection_run_id") and REVIEW_DATABASE.exists()
                    else None
                )
            except sqlite3.Error as error:
                review_record = None
                st.error(f"Could not load review record: {error}")
            report_text = append_review_to_report(
                inspection_result["inspection_report"], review_record
            )
            st.code(report_text, language="text")
            st.download_button(
                "Download Inspection Report",
                data=report_text,
                file_name=f"{Path(filename).stem}_inspection_report.txt",
                mime="text/plain",
            )
            st.caption(
                "Simulated uncertainty and dataset annotations." if demo_mode else
                "Model predictions and frozen policy uncertainty. No safety clearance is provided."
            )
        else:
            st.info("Run LangGraph Inspection to generate the report.")
else:
    st.warning("Select or upload a substation image to begin.")


st.divider()
with st.expander("Performance and API usage", expanded=False):
    st.caption("Measured application events only. No image bytes, prompts or API keys are stored. Simulated cases are excluded by default.")
    include_demo = st.checkbox("Include simulated demonstrations", key="perf_include_demo")
    try:
        rows = read_events(user_id=None if authenticated_account["role"] == "admin" else authenticated_account["user_id"])
        events = pd.DataFrame(rows)
        if not events.empty and not include_demo:
            events = events[events["is_simulated"] == 0]
        if events.empty:
            st.info("No recorded performance events yet. Run an inspection to collect measurements.")
        else:
            graphs = events[events["stage"] == "graph"]
            assessments = events[events["stage"] == "assessment"]
            attempts = graphs[graphs["api_attempted"] == 1]
            completed = attempts[attempts["api_status"] == "completed"]
            # Count distinct completed inspection runs, not graph re-executions.
            valid = graphs[graphs["status"] == "completed"]
            runs = set(valid["inspection_run_id"].dropna())
            requested = set(graphs.loc[graphs["llm_requested"] == 1, "inspection_run_id"].dropna())
            unknown_attempts = set(graphs.loc[graphs["api_attempted"].isna(), "inspection_run_id"].dropna())
            review = set(valid.loc[valid["human_review_required"] == 1, "inspection_run_id"].dropna())
            cols = st.columns(4)
            cols[0].metric("Completed model assessments", int((assessments["status"] == "completed").sum()))
            cols[1].metric("Completed inspection runs", len(runs))
            cols[2].metric("LLM SDK calls attempted", len(attempts))
            cols[3].metric("Runs without LLM request", len(runs - requested - unknown_attempts))
            cols = st.columns(4)
            cols[0].metric("Successful explanations", len(completed))
            cols[1].metric("Failed API attempts", int((attempts["api_status"] == "failed").sum()))
            cols[2].metric("Runs requiring review", len(review))
            known = attempts["total_tokens"].dropna()
            cols[3].metric("Reported total tokens", int(known.sum()) if len(known) else "Unavailable")
            st.caption(f"Token metadata available for {len(known)} of {len(attempts)} attempted SDK calls. Missing counts are not zero. SDK calls are not necessarily provider quota units.")
            measurements = []
            for field in ("segmentation_seconds", "uncertainty_seconds", "assessment_seconds", "graph_seconds", "llm_latency_seconds", "input_tokens", "output_tokens", "thinking_tokens", "total_tokens"):
                observed = pd.to_numeric(events[field], errors="coerce").dropna()
                measurements.append({"Metric": field, "Observations": len(observed),
                                     "Mean": round(observed.mean(), 4) if len(observed) else None,
                                     "Median": round(observed.median(), 4) if len(observed) else None})
            st.dataframe(pd.DataFrame(measurements), hide_index=True)
            st.dataframe(events, hide_index=True, use_container_width=True)
            st.download_button("Download performance events (CSV)", events.to_csv(index=False),
                               file_name="inspection_performance.csv", mime="text/csv")
            st.caption("Assessment time includes model initialization on cold runs, lock wait and file checks. Graph time includes any LLM call; do not add LLM latency again. Separate button clicks exclude user waiting time. No always-invoke baseline has been measured yet.")
    except (sqlite3.Error, OSError, ValueError) as error:
        st.error(f"Performance log unavailable: {error}")
