import atexit
import os
import threading
import time
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from modules.ai_voice import AIVoice
from modules.crawler import get_daily_bundle, get_taipei_weather, get_news
from modules.vision_ar import VisionAR

try:
    from linebot.v3.messaging import (
        ApiClient,
        Configuration,
        MessagingApi,
        MessagingApiBlob,
        PushMessageRequest,
        TextMessage,
    )
    from linebot.v3.webhook import WebhookHandler
    from linebot.v3.exceptions import InvalidSignatureError
    from linebot.v3.webhooks import MessageEvent, TextMessageContent
    LINE_V3_AVAILABLE = True
except Exception:
    LINE_V3_AVAILABLE = False
    ApiClient = Configuration = MessagingApi = MessagingApiBlob = PushMessageRequest = TextMessage = None
    WebhookHandler = InvalidSignatureError = MessageEvent = TextMessageContent = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_MEDIA_DIR = os.path.join(BASE_DIR, "static", "media")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

app = Flask(__name__, static_folder="static", template_folder="templates")

vision = VisionAR()
ai_voice = AIVoice()

# ----- Camera state -----
camera_lock = threading.Lock()
camera = None
latest_frame = None
latest_info = {"name": "Guest", "ar": "none", "face_detected": False, "skin": {"comment": "no face"}}
camera_running = False
camera_thread = None


def open_camera():
    global camera
    if camera is not None and camera.isOpened():
        return camera
    for idx in [0, 1]:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera = cap
            return camera
        try:
            cap.release()
        except Exception:
            pass
    camera = None
    return None


def camera_loop():
    global latest_frame, latest_info, camera_running
    camera_running = True
    while camera_running:
        cap = open_camera()
        if cap is None:
            frame = _placeholder_frame("Camera not available")
            info = {"name": "Guest", "ar": vision.get_ar_name(), "face_detected": False, "skin": {"comment": "camera unavailable"}}
            with camera_lock:
                latest_frame = frame
                latest_info = info
            time.sleep(0.5)
            continue
        ok, frame = cap.read()
        if not ok or frame is None:
            with camera_lock:
                try:
                    cap.release()
                except Exception:
                    pass
            globals()["camera"] = None
            time.sleep(0.2)
            continue
        try:
            processed, info = vision.process_frame(frame)
        except Exception:
            processed, info = frame, {"name": "Guest", "ar": vision.get_ar_name(), "face_detected": False, "skin": {"comment": "processing error"}}
        with camera_lock:
            latest_frame = processed
            latest_info = info
        time.sleep(0.03)


def _placeholder_frame(text="No Camera"):
    import numpy as np
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:] = (15, 15, 15)
    cv2.putText(img, "Magic Mirror", (430, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 255), 3)
    cv2.putText(img, text, (420, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    cv2.putText(img, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (470, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2)
    return img


def ensure_camera_thread():
    global camera_thread
    if camera_thread is None or not camera_thread.is_alive():
        camera_thread = threading.Thread(target=camera_loop, daemon=True)
        camera_thread.start()


def generate_mjpeg():
    ensure_camera_thread()
    while True:
        with camera_lock:
            frame = latest_frame.copy() if latest_frame is not None else None
        if frame is None:
            frame = _placeholder_frame("Starting camera...")
        ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        time.sleep(0.05)


# ----- LINE Bot (v3) -----
LINE_CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
LINE_CHANNEL_SECRET = os.environ.get("LINE_CHANNEL_SECRET", "").strip()
LINE_USER_ID = os.environ.get("LINE_USER_ID", "").strip()

line_handler = None
line_configuration = None
if LINE_V3_AVAILABLE and LINE_CHANNEL_SECRET:
    try:
        line_handler = WebhookHandler(LINE_CHANNEL_SECRET)
    except Exception:
        line_handler = None
if LINE_V3_AVAILABLE and LINE_CHANNEL_ACCESS_TOKEN:
    try:
        line_configuration = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)
    except Exception:
        line_configuration = None


def line_status():
    ready = bool(LINE_V3_AVAILABLE and line_configuration and LINE_USER_ID)
    mode = "live" if ready else "simulate"
    reason = ""
    if not LINE_V3_AVAILABLE:
        reason = "line-bot-sdk v3 not available"
    elif not LINE_CHANNEL_ACCESS_TOKEN:
        reason = "LINE_CHANNEL_ACCESS_TOKEN not set"
    elif not LINE_USER_ID:
        reason = "LINE_USER_ID not set"
    return {"ready": ready, "mode": mode, "reason": reason, "has_secret": bool(LINE_CHANNEL_SECRET)}


def push_line_message(text):
    status = line_status()
    if not status["ready"]:
        print(f"[LINE SIMULATE] {text}")
        return {"ok": True, "simulated": True, "message": f"Simulated LINE push ({status['reason'] or 'not configured'}).", "text": text}
    try:
        with ApiClient(line_configuration) as api_client:
            api = MessagingApi(api_client)
            api.push_message(PushMessageRequest(to=LINE_USER_ID, messages=[TextMessage(text=text)]))
        return {"ok": True, "simulated": False, "message": "LINE message sent."}
    except Exception as e:
        print(f"[LINE ERROR] {e}")
        return {"ok": False, "simulated": False, "message": f"LINE send failed: {e}"}


# ----- Shared context for AI/UI -----
_state = {
    "mode": "home",
    "last_bundle": None,
    "last_bundle_ts": 0,
    "calendar": [
        {"time": "09:00", "title": "團隊站立會議"},
        {"time": "14:00", "title": "客戶簡報"},
        {"time": "19:00", "title": "健身/運動"},
    ],
    "tasks": [
        {"text": "回覆主管郵件", "done": False},
        {"text": "確認專案進度", "done": False},
        {"text": "繳交本週報告", "done": False},
    ],
    "packages": [
        {"id": "PKG-001", "status": "arrived", "desc": "蝦皮包裹 - 管理室"},
        {"id": "PKG-002", "status": "pending", "desc": "momo 包裹 - 配送中"},
    ],
    "iot": {
        "light": False,
        "ac": False,
        "fan": False,
        "purifier": False,
    },
}
_state_lock = threading.Lock()


def get_bundle_cached(force=False, ttl=120):
    now = time.time()
    with _state_lock:
        if not force and _state["last_bundle"] and (now - _state["last_bundle_ts"] < ttl):
            return _state["last_bundle"]
    bundle = get_daily_bundle()
    with _state_lock:
        _state["last_bundle"] = bundle
        _state["last_bundle_ts"] = now
    return bundle


def current_context():
    bundle = get_bundle_cached()
    with camera_lock:
        name = latest_info.get("name") or "Guest"
    return {
        "weather": bundle.get("weather", {}),
        "news": bundle.get("news", {}),
        "news_brief": bundle.get("news_brief", ""),
        "name": name,
    }


# ----- Routes -----
@app.route("/")
def index():
    return render_template("mirror.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    bundle = get_bundle_cached()
    with camera_lock:
        info = dict(latest_info)
    with _state_lock:
        state = {
            "mode": _state["mode"],
            "iot": dict(_state["iot"]),
            "tasks": list(_state["tasks"]),
            "packages": list(_state["packages"]),
            "calendar": list(_state["calendar"]),
        }
    return jsonify({
        "ok": True,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "vision": info,
        "weather": bundle.get("weather", {}),
        "news": bundle.get("news", {}),
        "state": state,
        "line": line_status(),
        "ai": {"gemini": ai_voice.gemini_available(), "tts": ai_voice.tts_available(), "stt": ai_voice.stt_available()},
    })


@app.route("/api/weather")
def api_weather():
    return jsonify({"ok": True, "weather": get_taipei_weather()})


@app.route("/api/news")
def api_news():
    return jsonify({"ok": True, "news": get_news(limit=5)})


@app.route("/api/register_face", methods=["POST"])
def api_register_face():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "message": "Name is required."}), 400
    with camera_lock:
        frame = latest_frame.copy() if latest_frame is not None else None
    if frame is None:
        return jsonify({"ok": False, "message": "Camera frame not ready."}), 503
    # use original orientation for registration? frame is already mirrored; fine for consistency
    result = vision.register_face(name, frame)
    status = 200 if result.get("ok") else 400
    return jsonify(result), status


@app.route("/api/switch_ar", methods=["POST"])
def api_switch_ar():
    ar = vision.cycle_ar()
    return jsonify({"ok": True, "ar": ar, "message": f"AR switched to {ar}."})


@app.route("/api/mode", methods=["POST"])
def api_mode():
    data = request.get_json(silent=True) or {}
    mode = (data.get("mode") or "home").strip().lower()
    if mode not in {"home", "service", "checkin", "community"}:
        return jsonify({"ok": False, "message": "Invalid mode."}), 400
    with _state_lock:
        _state["mode"] = mode
    return jsonify({"ok": True, "mode": mode})


@app.route("/api/iot", methods=["GET", "POST"])
def api_iot():
    with _state_lock:
        if request.method == "GET":
            return jsonify({"ok": True, "iot": dict(_state["iot"])})
        data = request.get_json(silent=True) or {}
        device = (data.get("device") or "").strip().lower()
        if device not in _state["iot"]:
            return jsonify({"ok": False, "message": "Unknown device."}), 400
        if "value" in data:
            _state["iot"][device] = bool(data["value"])
        else:
            _state["iot"][device] = not _state["iot"][device]
        return jsonify({"ok": True, "iot": dict(_state["iot"]), "device": device, "value": _state["iot"][device]})


@app.route("/api/tasks", methods=["GET", "POST"])
def api_tasks():
    with _state_lock:
        if request.method == "GET":
            return jsonify({"ok": True, "tasks": list(_state["tasks"]), "calendar": list(_state["calendar"])})
        data = request.get_json(silent=True) or {}
        action = data.get("action")
        if action == "toggle" and isinstance(data.get("index"), int):
            idx = data["index"]
            if 0 <= idx < len(_state["tasks"]):
                _state["tasks"][idx]["done"] = not _state["tasks"][idx]["done"]
        elif action == "add" and data.get("text"):
            _state["tasks"].append({"text": str(data["text"])[:80], "done": False})
        elif action == "clear_done":
            _state["tasks"] = [t for t in _state["tasks"] if not t.get("done")]
        return jsonify({"ok": True, "tasks": list(_state["tasks"])})


@app.route("/api/packages", methods=["GET", "POST"])
def api_packages():
    with _state_lock:
        if request.method == "GET":
            return jsonify({"ok": True, "packages": list(_state["packages"])})
        data = request.get_json(silent=True) or {}
        action = data.get("action")
        if action == "add":
            desc = str(data.get("desc") or "New package").strip()[:60]
            new_id = f"PKG-{len(_state['packages']) + 1:03d}"
            _state["packages"].append({"id": new_id, "status": "arrived", "desc": desc})
        elif action == "pickup" and data.get("id"):
            for p in _state["packages"]:
                if p["id"] == data["id"]:
                    p["status"] = "picked_up"
        return jsonify({"ok": True, "packages": list(_state["packages"])})


@app.route("/api/media")
def api_media():
    os.makedirs(STATIC_MEDIA_DIR, exist_ok=True)
    files = []
    for fn in sorted(os.listdir(STATIC_MEDIA_DIR)):
        lower = fn.lower()
        if lower.endswith((".mp3", ".wav", ".ogg", ".m4a", ".mp4", ".webm", ".mov")):
            kind = "video" if lower.endswith((".mp4", ".webm", ".mov")) else "audio"
            files.append({"name": fn, "url": f"/static/media/{fn}", "type": kind})
    return jsonify({"ok": True, "files": files})


@app.route("/api/assistant", methods=["POST"])
def api_assistant():
    data = request.get_json(silent=True) or {}
    mode = (data.get("mode") or "home").strip().lower()
    text = (data.get("text") or "").strip()
    speak = bool(data.get("speak", True))
    context = current_context()
    with _state_lock:
        context["calendar"] = list(_state["calendar"])
        context["tasks"] = list(_state["tasks"])
        context["packages"] = list(_state["packages"])
        if mode not in {"home", "service", "checkin", "community"}:
            mode = _state["mode"]
    result = ai_voice.smart_reply(mode=mode, user_text=text, context=context, speak=speak)
    return jsonify({"ok": True, "mode": mode, "user_text": text, "reply": result["reply"]["text"], "source": result["reply"]["source"], "speech": result.get("speech")})


@app.route("/api/morning_briefing", methods=["POST"])
def api_morning_briefing():
    data = request.get_json(silent=True) or {}
    speak = bool(data.get("speak", True))
    mode = (data.get("mode") or "home").strip().lower()
    context = current_context()
    # force refresh bundle for briefing
    bundle = get_bundle_cached(force=True)
    context["weather"] = bundle.get("weather", {})
    context["news_brief"] = bundle.get("news_brief", "")
    prompt = "請做早安播報，包含台北天氣、空氣品質、紫外線、降雨與新聞重點，並給今日穿搭與運勢提醒。"
    result = ai_voice.smart_reply(mode=mode, user_text=prompt, context=context, speak=speak)
    return jsonify({"ok": True, "reply": result["reply"]["text"], "source": result["reply"]["source"], "weather": context["weather"], "news_brief": context["news_brief"]})


@app.route("/api/listen", methods=["POST"])
def api_listen():
    data = request.get_json(silent=True) or {}
    timeout = int(data.get("timeout", 5))
    phrase_time_limit = int(data.get("phrase_time_limit", 8))
    result = ai_voice.listen_once(timeout=timeout, phrase_time_limit=phrase_time_limit, language="zh-TW")
    return jsonify(result)


@app.route("/api/line/push", methods=["POST"])
def api_line_push():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        # build a default notification from context
        ctx = current_context()
        pkg_count = 0
        with _state_lock:
            pkg_count = len([p for p in _state["packages"] if p.get("status") == "arrived"])
        text = f"魔鏡通知：{ctx.get('name','訪客')} 您好，台北{ctx['weather'].get('temperature','N/A')}度，降雨機率{ctx['weather'].get('rain_probability','N/A')}%。待領包裹{pkg_count}件。"
    result = push_line_message(text)
    return jsonify(result)


@app.route("/callback", methods=["POST"])
def line_callback():
    if not line_handler:
        # simulate mode: accept but do nothing harmful
        body = request.get_data(as_text=True) or ""
        print(f"[LINE CALLBACK SIMULATE] {body[:500]}")
        return "OK (simulate)", 200

    signature = request.headers.get("X-Line-Signature", "")
    body = request.get_data(as_text=True)
    try:
        line_handler.handle(body, signature)
    except InvalidSignatureError:
        return "Invalid signature", 400
    except Exception as e:
        print(f"[LINE CALLBACK ERROR] {e}")
        return "OK", 200
    return "OK", 200


if LINE_V3_AVAILABLE and line_handler:
    @line_handler.add(MessageEvent, message=TextMessageContent)
    def handle_text_message(event):
        try:
            user_text = event.message.text
            context = current_context()
            with _state_lock:
                mode = _state["mode"]
            reply = ai_voice.generate_reply(mode=mode, user_text=user_text, context=context)
            with ApiClient(line_configuration) as api_client:
                api = MessagingApi(api_client)
                api.reply_message(
                    {
                        "replyToken": event.reply_token,
                        "messages": [TextMessage(text=reply["text"][:1000])],
                    }
                )
        except Exception as e:
            print(f"[LINE HANDLER ERROR] {e}")


@app.route("/static/media/<path:filename>")
def serve_media(filename):
    return send_from_directory(STATIC_MEDIA_DIR, filename)


def cleanup():
    global camera_running, camera
    camera_running = False
    try:
        if camera is not None:
            camera.release()
    except Exception:
        pass


atexit.register(cleanup)


if __name__ == "__main__":
    os.makedirs(STATIC_MEDIA_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    ensure_camera_thread()
    # Pre-warm bundle in background (non-blocking feel)
    threading.Thread(target=get_bundle_cached, kwargs={"force": True}, daemon=True).start()
    print("Magic Mirror starting on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
