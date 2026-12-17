import asyncio
import os
import tempfile
import threading
import time
from datetime import datetime

try:
    import pygame
except Exception:
    pygame = None

try:
    import edge_tts
except Exception:
    edge_tts = None

try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    from google import genai
except Exception:
    genai = None


DEFAULT_TTS_VOICE = "zh-TW-HsiaoChenNeural"
GEMINI_MODEL = "gemini-3.8-flash"


class AIVoice:
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.client = None
        self._init_client()
        self._tts_lock = threading.Lock()
        self._mixer_ready = False
        self._recognizer = sr.Recognizer() if sr else None
        self._mic_available = None

    def _init_client(self):
        if self.api_key and genai is not None:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception:
                self.client = None
        else:
            self.client = None

    def gemini_available(self):
        return self.client is not None

    def tts_available(self):
        return edge_tts is not None and pygame is not None

    def stt_available(self):
        if sr is None:
            return False
        if self._mic_available is not None:
            return self._mic_available
        try:
            # Just check that PyAudio/mic backend exists; don't open device for long.
            names = sr.Microphone.list_microphone_names()
            self._mic_available = len(names) > 0
        except Exception:
            self._mic_available = False
        return self._mic_available

    def _ensure_mixer(self):
        if pygame is None:
            return False
        if self._mixer_ready:
            return True
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._mixer_ready = True
            return True
        except Exception:
            self._mixer_ready = False
            return False

    def speak(self, text, voice=DEFAULT_TTS_VOICE):
        """Generate TTS with edge-tts and play with pygame. Returns status dict."""
        text = (text or "").strip()
        if not text:
            return {"ok": False, "message": "No text to speak."}
        if edge_tts is None:
            return {"ok": False, "message": "edge-tts not installed."}
        if pygame is None:
            return {"ok": False, "message": "pygame not installed."}
        if not self._ensure_mixer():
            return {"ok": False, "message": "Audio mixer unavailable."}

        def _run():
            with self._tts_lock:
                tmp_path = None
                try:
                    fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
                    os.close(fd)

                    async def _save():
                        communicate = edge_tts.Communicate(text, voice)
                        await communicate.save(tmp_path)

                    try:
                        asyncio.run(_save())
                    except RuntimeError:
                        # in case an event loop exists in this thread
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        loop.run_until_complete(_save())
                        loop.close()

                    pygame.mixer.music.load(tmp_path)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    return True, None
                except Exception as e:
                    return False, str(e)
                finally:
                    try:
                        if tmp_path and os.path.exists(tmp_path):
                            # ensure released
                            try:
                                pygame.mixer.music.unload()
                            except Exception:
                                pass
                            os.remove(tmp_path)
                    except Exception:
                        pass

        ok, err = _run()
        if ok:
            return {"ok": True, "message": "Spoken."}
        return {"ok": False, "message": f"TTS error: {err}"}

    def speak_async(self, text, voice=DEFAULT_TTS_VOICE):
        t = threading.Thread(target=self.speak, args=(text, voice), daemon=True)
        t.start()
        return {"ok": True, "message": "Speaking in background."}

    def listen_once(self, timeout=5, phrase_time_limit=8, language="zh-TW"):
        """Listen from microphone once. Safe fallback when unavailable."""
        if sr is None:
            return {"ok": False, "text": "", "message": "SpeechRecognition not installed."}
        try:
            with sr.Microphone() as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self._recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            # try Google Web Speech API (free, may fail offline)
            text = self._recognizer.recognize_google(audio, language=language)
            return {"ok": True, "text": text, "message": "Recognized."}
        except sr.WaitTimeoutError:
            return {"ok": False, "text": "", "message": "Listening timed out."}
        except AttributeError:
            # common when PyAudio missing
            return {"ok": False, "text": "", "message": "Microphone backend unavailable (PyAudio missing)."}
        except Exception as e:
            msg = str(e)
            if "PyAudio" in msg or "pyaudio" in msg:
                return {"ok": False, "text": "", "message": "Microphone unavailable (PyAudio missing)."}
            return {"ok": False, "text": "", "message": f"STT error: {msg}"}

    def _build_prompt(self, mode, user_text, context):
        weather = context.get("weather", {})
        news_brief = context.get("news_brief", "")
        name = context.get("name") or "Guest"
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        mode_desc = {
            "home": "家用模式：關心日程、穿搭、運勢、天氣與生活提醒。",
            "service": "客服模式：提供優惠資訊、業務申辦引導、親切專業客服。",
            "checkin": "簽到模式：門禁刷臉、簽到確認、交辦事項提醒。",
            "community": "社區模式：包裹收發、社區公告、訪客與住戶提醒。",
        }.get(mode, "家用模式")
        weather_line = (
            f"天氣:{weather.get('weather','N/A')}, 溫度:{weather.get('temperature','N/A')}C, "
            f"體感:{weather.get('apparent_temperature','N/A')}C, 降雨機率:{weather.get('rain_probability','N/A')}%, "
            f"UV:{weather.get('uv_max', weather.get('uv_index','N/A'))}, AQI:{weather.get('us_aqi','N/A')}({weather.get('aqi_level','N/A')}), "
            f"PM2.5:{weather.get('pm2_5','N/A')}. 建議:{weather.get('advice','')}"
        )
        prompt = f"""
你是「現代魔鏡」AI 助理，請用繁體中文回答，語氣自然簡潔（80-150字以內），可口語播報。
現在時間：{now}
模式：{mode_desc}
使用者名稱：{name}
即時資訊：{weather_line}
新聞摘要：{news_brief}
使用者說：{user_text or '請給我今天的重點提醒'}

請依模式給出實用回覆：
- home：包含早安/問候、天氣穿搭建議、今日運勢一句、行事曆提醒。
- service：包含優惠推薦與申辦/客服引導。
- checkin：包含簽到/門禁狀態與交辦事項提醒。
- community：包含包裹收發與社區通知重點。
不要使用 markdown 標題，不要過長。
""".strip()
        return prompt

    def _fallback_reply(self, mode, user_text, context):
        weather = context.get("weather", {})
        name = context.get("name") or "訪客"
        temp = weather.get("temperature", "N/A")
        rain = weather.get("rain_probability", "N/A")
        uv = weather.get("uv_max", weather.get("uv_index", "N/A"))
        aqi = weather.get("aqi_level", "N/A")
        advice = weather.get("advice") or "祝你有美好的一天。"
        news_brief = context.get("news_brief") or "目前無法取得新聞摘要。"
        if mode == "service":
            return f"{name}您好，歡迎來到客服模式。今日優惠：新申辦方案享 95 折，申辦/續約請說「我要申辦」。台北目前{temp}度、降雨機率{rain}%，{advice}"
        if mode == "checkin":
            return f"{name}，簽到模式已啟動。門禁刷臉可正常使用，交辦事項：請確認今日會議與信件。外出前提醒：台北{temp}度、AQI {aqi}，{advice}"
        if mode == "community":
            return f"{name}您好，社區模式提醒您：包裹櫃有待領件時會通知管理室。今日台北{temp}度、降雨機率{rain}%。社區公告請留意公告欄。"
        # home
        return (
            f"早安{name}！台北現在{temp}度，降雨機率{rain}%，UV {uv}，空氣品質{aqi}。{advice}"
            f"今日運勢：適合整理計畫、穩步前進。行事曆提醒：記得確認今天的重要行程。新聞重點：{news_brief}"
        )

    def generate_reply(self, mode, user_text, context):
        """Generate AI reply using Gemini, fallback to rule-based reply."""
        prompt = self._build_prompt(mode, user_text, context)
        if self.client is None:
            return {"ok": True, "text": self._fallback_reply(mode, user_text, context), "source": "fallback"}

        try:
            resp = self.client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            text = getattr(resp, "text", None) or ""
            text = text.strip()
            if not text:
                raise ValueError("empty response")
            return {"ok": True, "text": text, "source": "gemini"}
        except Exception:
            return {"ok": True, "text": self._fallback_reply(mode, user_text, context), "source": "fallback"}

    def smart_reply(self, mode, user_text, context, speak=True):
        reply = self.generate_reply(mode, user_text, context)
        speech = None
        if speak:
            # Use async to avoid blocking HTTP response
            speech = self.speak_async(reply["text"])
        return {"reply": reply, "speech": speech}
