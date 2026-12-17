# Magic Mirror

一個以 Flask + OpenCV 打造的智慧魔鏡原型，整合即時鏡頭影像、人臉辨識、AR 疊圖、天氣/空氣品質/新聞資訊、AI 語音助理與 LINE 通知。

![Magic Mirror 畫面](docs/screenshot.png)

## 功能特色

- **即時鏡頭串流**：MJPEG 影像串流，顯示於網頁魔鏡介面
- **人臉辨識（LBPH）**：可註冊人臉並辨識訪客身分
- **AR 疊圖效果**：支援 `hat` / `glasses` / `jacket` 等 PNG 疊圖切換
- **膚況簡易分析**：基於臉部 ROI 的亮度/紅潤/偏黃指標提示
- **生活資訊面板**：台北天氣、降雨機率、UV、AQI/PM2.5、新聞摘要（Google News RSS）
- **AI 語音助理**：Gemini 生成回覆（無金鑰時自動 fallback）、edge-tts 語音播放、語音輸入（SpeechRecognition）
- **多模式介面**：`home` / `service` / `checkin` / `community`
- **IoT / 待辦 / 包裹模擬**：前端面板與後端 API 狀態同步
- **LINE Bot（v3）**：可推播通知與 webhook 回覆（未設定時自動模擬）

## 專案結構

```text
.
├─ app.py                 # Flask 主程式與 API
├─ requirements.txt       # Python 依賴
├─ templates/
│  └─ mirror.html         # 魔鏡前端頁面
├─ modules/
│  ├─ vision_ar.py        # 攝影機、人臉辨識、AR、膚況分析
│  ├─ ai_voice.py         # Gemini/edge-tts/語音辨識
│  └─ crawler.py          # 天氣/AQI/新聞抓取
├─ static/
│  └─ media/              # 本機音訊/影片播放檔案（mp3/mp4 等）
├─ assets/                # AR PNG 素材（hat.png / glasses.png / jacket.png）
├─ data/
│  ├─ faces/              # 註冊人臉樣本
│  ├─ labels.json         # 人臉標籤
│  └─ lbph_model.yml      # 訓練後模型
└─ docs/
   └─ screenshot.png      # README 示意圖（自行放置）
```

## 環境需求

- Python 3.10+（建議）
- Windows（目前相機開啟使用 `cv2.CAP_DSHOW`）
- 可用 webcam
- 麥克風（若要使用語音輸入）

## 安裝與啟動

```powershell
# 1) 建立/啟用虛擬環境（可選）
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2) 安裝依賴
pip install -r requirements.txt

# 3) 啟動
python app.py
```

啟動後開啟：`http://127.0.0.1:5000`

## 環境變數（選用）

| 變數 | 用途 |
|---|---|
| `GEMINI_API_KEY` | 啟用 Gemini AI 回覆（未設定則使用 fallback） |
| `LINE_CHANNEL_ACCESS_TOKEN` | LINE Messaging API 推播/回覆 |
| `LINE_CHANNEL_SECRET` | LINE webhook 驗證 |
| `LINE_USER_ID` | LINE 推播目標使用者 |

PowerShell 範例：

```powershell
$env:GEMINI_API_KEY="your_key"
$env:LINE_CHANNEL_ACCESS_TOKEN="your_token"
$env:LINE_CHANNEL_SECRET="your_secret"
$env:LINE_USER_ID="your_user_id"
python app.py
```

## 使用說明

- 在畫面中輸入姓名後按 **註冊人臉**，系統會擷取當前鏡頭人臉樣本並訓練 LBPH 模型
- 按 **切換 AR 道具** 可輪換 `none/hat/glasses/jacket`
- 將 `hat.png` / `glasses.png` / `jacket.png` 放入 `assets/` 以啟用對應 AR 疊圖
- 將 mp3/mp4 等檔案放入 `static/media/` 可在右側播放器播放
- 按 **晨間簡報** 會彙整天氣與新聞重點並產生語音回覆

## 主要 API

- `GET /`：魔鏡頁面
- `GET /video_feed`：攝影機串流
- `GET /api/status`：整體狀態（vision/weather/news/iot/line/ai）
- `GET /api/weather`、`GET /api/news`
- `POST /api/register_face`：註冊人臉 `{ "name": "..." }`
- `POST /api/switch_ar`：切換 AR
- `POST /api/assistant`：AI 對話
- `POST /api/morning_briefing`：晨間簡報
- `POST /api/listen`：語音辨識
- `POST /api/line/push`：推播 LINE 訊息
- `POST /callback`：LINE webhook

## 注意事項

- `pyaudio` 在 Windows 上可能需要額外安裝步驟；若未安裝，語音輸入會自動不可用
- 未設定 Gemini/LINE 金鑰時，系統仍可啟動並以模擬/備援模式運作
- 人臉辨識與膚況分析為原型級實作，不代表醫療或身分驗證精度

## License

未指定（可依需求補上）。
