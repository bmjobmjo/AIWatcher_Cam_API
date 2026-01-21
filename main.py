import base64
import json
import logging
import os
import time # Import the time module
import uuid
from datetime import date, datetime

import pytz
import requests
from flask import Flask, request, jsonify
from google.cloud import firestore
from google.cloud import storage

# ===============================
# Logging Configuration
# ===============================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)

# ===============================
# Lazy Clients
# ===============================
db = None
storage_client = None


def get_db():
    global db
    if db is None:
        db = firestore.Client()
    return db


def get_storage():
    global storage_client
    if storage_client is None:
        storage_client = storage.Client()
    return storage_client


def json_serial(obj):
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    return str(obj)


# ===============================
# Utility helpers (UNCHANGED)
# ===============================
_ALL_DAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}


def _normalize_days(value):
    if not value or not isinstance(value, list):
        return None
    days = [str(d).strip() for d in value if d]
    if not days:
        return None
    days_lower = {d.lower() for d in days}
    if _ALL_DAYS.issubset(days_lower):
        return "All"
    return days


def _coerce_int(value):
    try:
        return int(value)
    except Exception:
        return None


def build_user_instructions_payload(prompts):
    instructions = []
    for prompt in prompts or []:
        if not isinstance(prompt, dict):
            continue

        out = {}

        out["prompt_id"] = prompt.get("promptId") or prompt.get("prompt_id") or prompt.get("id")
        out["prompt_text"] = (
            prompt.get("prompt_text")
            or prompt.get("promptText")
            or prompt.get("PromptText")
            or prompt.get("text")
        )

        out["start_time"] = prompt.get("start_time") or prompt.get("startTime")
        out["end_time"] = prompt.get("end_time") or prompt.get("endTime")

        days = (
            prompt.get("active_days")
            or prompt.get("activeDays")
            or prompt.get("days")
        )
        out["days"] = _normalize_days(days) or "All"

        interval = (
            prompt.get("detection_interval")
            or prompt.get("interval_seconds")
            or prompt.get("capture_interval")
        )
        interval = _coerce_int(interval)
        if interval:
            out["detection_interval"] = interval

        method = prompt.get("detection_method") or "interval"
        out["detection_method"] = method.lower()

        instructions.append(out)

    return instructions


# ===============================
# Storage
# ===============================
def upload_image_to_bucket(file_obj, project_id):
    client = get_storage()
    bucket_name = os.getenv("BUCKET_NAME", f"aiwatcher-images-{project_id}")

    try:
        bucket = client.get_bucket(bucket_name)
    except Exception:
        bucket = client.create_bucket(bucket_name)

    filename = f"{uuid.uuid4()}.jpg"
    blob = bucket.blob(filename)
    file_obj.seek(0)
    blob.upload_from_file(file_obj, content_type="image/jpeg")
    return filename, bucket_name


# ===============================
# Prompt + Gemini logic (UNCHANGED)
# ===============================
def get_active_prompts_logic(device_id, timezone_str="Asia/Kolkata"):
    client = get_db()
    # Explicitly handle None or missing timezone
    if timezone_str is None or not timezone_str.strip():
        timezone_str = "Asia/Kolkata"  # Or any valid IANA timezone like "UTC"
    try:
        tz = pytz.timezone(timezone_str)
    except Exception:
        tz = pytz.timezone("Asia/Kolkata")
        
    now = datetime.now(tz)
    current_day = now.strftime("%A").lower()
    current_time = now.strftime("%H:%M:%S")

    logging.info(f"Looking for prompts for deviceId={device_id}")

    docs = list(
        client.collection("prompts")
        .where("deviceId", "==", device_id)
        .where("is_active", "==", True)
        .stream()
    )

    active = []
    for doc in docs:
        d = doc.to_dict()
        days = [x.lower() for x in d.get("active_days", [])]
        if days and current_day not in days:
            continue
        if d.get("start_time") and d.get("end_time"):
            if not (d["start_time"] <= current_time <= d["end_time"]):
                continue
        d["promptId"] = doc.id
        active.append(d)

    logging.info(f"Found {len(active)} active prompts.")
    return active, tz

def get_gemini_key_from_db():
    client = get_db()
    docs = (
        client.collection("api_keys")
        .where("service", "==", "gemini")
        .where("status", "==", "active")
        .limit(1)
        .stream()
    )

    for doc in docs:
        return doc.to_dict().get("apiKey")

    return None



def get_recent_events_str(device_id: str, limit: int = 10):
    client = get_db()
    try:
        events_ref = client.collection("events")

        docs = list(events_ref.where("deviceId", "==", device_id).limit(50).stream())
        if not docs:
            return "No recent history."

        docs.sort(key=lambda x: x.to_dict().get("timestamp", ""), reverse=True)
        recent_docs = docs[:limit]

        history_list = []
        for doc in recent_docs:
            d = doc.to_dict()
            history_list.append(
                {
                    "event_time": d.get("timestamp", ""),
                    "prompt_text": d.get("prompt_name", "") or d.get("promptId", "") or d.get("prompt_id", ""),
                    "description": d.get("description", "Unknown event"),
                    "detailed_desc": d.get("detailed_desc", ""),
                }
            )

        return json.dumps(history_list, indent=2)
    except Exception as e:
        logging.error(f"Failed to fetch history: {e}")
        return f"Unavailable ({str(e)})"


def call_gemini(image_bytes, prompts, tz, device_id, trigger_reason):
    # 1. Build Prompt First (so we can log it even if API key is missing)
    try:
        # Use absolute path to ensure file is found in Cloud Run
        basedir = os.path.abspath(os.path.dirname(__file__))
        template_path = os.path.join(basedir, "prompt_template.txt")
        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()
    except Exception as e:
        logging.error(f"Failed to read prompt_template.txt: {e}")
        template = "Instructions: {{user_instructions}}"
    
    # DEBUG: Log initial template content
    logging.info(f"DEBUG: Template after loading/fallback: {template[:200]}...")

    # Prepare context variables
    current_time_str = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
    time_zone_str = str(tz)
    last_events_str = get_recent_events_str(device_id, limit=10)
    instructions_json = json.dumps(build_user_instructions_payload(prompts), indent=2)

    # Inject context into template
    final_prompt = template.replace("{{current_time}}", current_time_str)
    final_prompt = final_prompt.replace("{{time_zone}}", time_zone_str)
    final_prompt = final_prompt.replace("{{last_events}}", last_events_str)
    final_prompt = final_prompt.replace("{{user_instructions}}", instructions_json)
    final_prompt = final_prompt.replace("{{trigger_reason}}", trigger_reason)
    
    # DEBUG: Log final prompt content
    logging.info(f"DEBUG: Final prompt before API call: {final_prompt[:500]}...")

    # 2. Get API Key (Env -> DB Fallback)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        api_key = get_gemini_key_from_db()

    if not api_key:
        logging.warning("GEMINI_API_KEY not set")
        return {"detections": [], "next_action": {}}, final_prompt, 0.0 # Return 0.0 for gemini_call_duration

    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    
    # Gemini API URL
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent?key={api_key}"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": final_prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64_image
                        }
                    },
                ]
            }
        ]
    }

    gemini_call_start_time = time.time() # Record start time for Gemini call
    try:
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        gemini_call_duration = time.time() - gemini_call_start_time # Calculate duration even on error
        logging.error(f"Gemini API request failed: {e}")
        if 'resp' in locals():
            logging.error(f"Response text: {resp.text[:500]}")
        return {"detections": [], "next_action": {}}, final_prompt, gemini_call_duration

    gemini_call_duration = time.time() - gemini_call_start_time # Calculate duration on success

    # Extract generated text safely
    try:
        raw = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as e:
        logging.error(f"Unexpected Gemini response structure: {data}")
        return {"detections": [], "next_action": {}}, final_prompt, gemini_call_duration

    # Clean markdown code blocks
    raw = raw.replace("```json", "").replace("```", "").strip()

    # Handle empty response
    if not raw:
        logging.warning("Gemini returned empty text after cleaning")
        return {"detections": [], "next_action": {}}, final_prompt, gemini_call_duration

    # Parse JSON with fallback
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse JSON from Gemini: {e}")
        logging.error(f"Raw output was: {raw!r}")
        return {"detections": [], "next_action": {}}, final_prompt, gemini_call_duration

    return parsed, final_prompt, gemini_call_duration

# ===============================
# MAIN API ENDPOINT (Cloud Run)
# ===============================
@app.route("/process-image", methods=["POST"])
def process_image():
    start_total_time = time.time() # Record start time for total function execution

    serial = request.form.get("serialNumber")
    api_key = request.form.get("apiKey")
    trigger = request.form.get("triggerReason", "Periodic")
    image = request.files.get("image")

    if not serial or not api_key or not image:
        return jsonify({"status": "error", "message": "Missing fields"}), 400

    client = get_db()

    # Validate API key
    keys = list(client.collection("appkeys").where("key", "==", api_key).limit(1).stream())
    if not keys or keys[0].to_dict().get("status") != "active":
        return jsonify({"status": "error", "message": "Invalid API key"}), 401

    # Find device
    logging.info(f"Searching for device with serial: {serial}")
    dev_docs = list(client.collection("devices").where("serialnumber", "==", serial).limit(1).stream())
    if not dev_docs:
         dev_docs = list(client.collection("devices").where("serial_number", "==", serial).limit(1).stream())
    
    if not dev_docs:
        logging.warning(f"Device NOT Found for Serial: {serial}")
        return jsonify({"status": "error", "message": "Device not found"}), 401

    device = dev_docs[0]
    device_id = device.id
    device_data = device.to_dict()
    
    # Device status check
    is_active = device_data.get("is_active")
    status = device_data.get("status")
    if (is_active is False) or (not is_active and status not in ("registered", "active")):
         return jsonify({"status": "error", "message": "Device inactive"}), 403

    # Prompts
    prompts, tz = get_active_prompts_logic(device_id, device_data.get("timezone"))

    image_bytes = image.read()
    filename, bucket = upload_image_to_bucket(image, os.getenv("GOOGLE_CLOUD_PROJECT"))

    ai_result, used_prompt, gemini_call_duration = call_gemini( # Modified return signature
        image_bytes, prompts, tz, device_id, trigger
    )

    image_url = f"https://storage.cloud.google.com/{bucket}/{filename}"

    # Try to find userId from device_data, then from the appkey data
    user_id = device_data.get("userId")
    if not user_id and keys: # Check if 'keys' list is not empty
        key_data = keys[0].to_dict()
        user_id = key_data.get("userId")

    end_total_time = time.time() # Record end time for total function execution
    total_execution_time = end_total_time - start_total_time

    try:
        client.collection("camera-image-processing-log").add(
            {
                "time": datetime.utcnow().isoformat() + "Z",
                "deviceId": device_id,
                "userId": user_id,
                "updatedGeminiPrompt": used_prompt,
                "geminiReturnedData": ai_result,
                "imageUrl": image_url,
                "mac_id": serial,
                "image_filename": filename,
                "trigger_reason": trigger,
                "prompt_count": len(prompts),
                "geminiCallDurationSeconds": gemini_call_duration, # New field
                "totalExecutionDurationSeconds": total_execution_time, # New field
            }
        )
    except Exception as e:
        logging.error(f"Logging Error: {e}")

    # === DEFENSIVE FIX START ===
    # Gemini sometimes returns a list with one object, e.g. [{...}]
    if isinstance(ai_result, list):
        if len(ai_result) > 0 and isinstance(ai_result[0], dict):
            ai_result = ai_result[0]  # Take the first (and usually only) item
        else:
            ai_result = {"detections": [], "next_action": {}}  # Fallback

    # If it's still not a dict (very rare), use safe fallback
    if not isinstance(ai_result, dict):
        ai_result = {"detections": [], "next_action": {}}
    
    # Save Events (Added from original snippet)
    events_saved = 0
    detections = ai_result.get("detections", [])
    
    # Create a lookup map for prompt text: {prompt_id: prompt_text}
    prompt_map = {p.get("promptId"): p.get("prompt_text") for p in prompts if p.get("promptId")}

    if isinstance(detections, list):
        for det in detections:
            if not isinstance(det, dict) or not det.get("detected"):
                continue

            p_id = det.get("prompt_id")
            # Lookup prompt text from our local map, fallback to what AI sent, then empty
            p_text = prompt_map.get(p_id) or det.get("prompt_text") or det.get("prompt_name") or ""

            event_id = f"event_{uuid.uuid4().hex[:12]}"
            event_doc = {
                "eventId": event_id,
                "deviceId": device_id,
                "mac_id": serial,
                "promptId": p_id,
                "prompt_name": p_text,
                "description": det.get("description"),
                "detailed_desc": det.get("detailed_desc", ""),
                "trigger_reason": trigger,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "image_file": filename,
            }
            client.collection("events").document(event_id).set(event_doc, merge=True)
            events_saved += 1


    # Now safely extract next_action
    next_action = ai_result.get("next_action", {}) or {}
    # === DEFENSIVE FIX END ===

    instructions = {
        "next_interval": next_action.get("next_image_interval", 60),
        "motion": next_action.get("motion_detected", False),
        "immediate": next_action.get("immediate_capture", False),
    }

    return jsonify({
        "status": "success",
        "events_processed": events_saved,
        "instructions": instructions
    }), 200
