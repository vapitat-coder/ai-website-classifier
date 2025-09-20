# -*- coding: utf-8 -*-
import io, os, time, base64
import numpy as np
from PIL import Image, ImageOps

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tensorflow.keras.models import load_model

# ===== Config =====
MODEL_PATH = os.environ.get("MODEL_PATH", r"C:\nong\AI\my_model.h5")  # เปลี่ยนเป็น .keras ได้
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", "224"))
CLASS_NAMES = ["Gambling", "Non-Gambling"]  # ให้ตรง pipeline เดิมของคุณ

# ===== Load model =====
model = load_model(MODEL_PATH)

def preprocess(im: Image.Image):
    im = ImageOps.fit(im.convert("RGB"), (INPUT_SIZE, INPUT_SIZE), Image.Resampling.LANCZOS)
    x = np.asarray(im, dtype=np.float32) / 255.0
    return np.expand_dims(x, 0)

def predict_array(x: np.ndarray):
    probs = model.predict(x, verbose=0)[0].astype(float).tolist()
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], probs, float(probs[idx])

def predict_image_bytes(img_bytes: bytes):
    im = Image.open(io.BytesIO(img_bytes))
    x = preprocess(im)
    return predict_array(x)

app = FastAPI(title="Keras Backend (TM-match)")

# CORS เปิดกว้างให้หน้า HTML เรียกได้
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"], allow_credentials=True
)

class Predict(BaseModel):
    label: str
    confidences: list
    best_confidence: float

class AnalyzeURLIn(BaseModel):
    url: str

@app.get("/health")
def health():
    return {
        "status": "ok",
        "backend": "keras",
        "model_path": MODEL_PATH,
        "input_size": INPUT_SIZE,
        "class_names": CLASS_NAMES
    }

@app.post("/predict", response_model=Predict)
async def predict(file: UploadFile = File(...)):
    im = Image.open(io.BytesIO(await file.read()))
    x = preprocess(im)
    label, probs, best = predict_array(x)
    return {"label": label, "confidences": probs, "best_confidence": best}

# ====== NEW: analyze_url ======
# ใช้ Playwright เปิดเว็บแบบ headless, แคปหน้าจอ แล้วส่งภาพเข้าโมเดล
@app.post("/analyze_url")
async def analyze_url(inp: AnalyzeURLIn):
    url = (inp.url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="url is required")
    if url.lower().startswith("www."):
        url = "https://" + url

    # lazy import เพื่อลด overhead ตอน startup
    try:
        from playwright.async_api import async_playwright
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"playwright not installed: {e}")

    t0 = time.perf_counter()

    # ปรับค่าพื้นฐานให้เหมาะกับเว็บทั่วไป
    VIEWPORT = {"width": 1366, "height": 768}
    NAV_TIMEOUT_MS = int(os.environ.get("NAV_TIMEOUT_MS", "20000"))  # 20s
    SS_FULLPAGE = os.environ.get("SS_FULLPAGE", "0") == "1"  # full page หรือ viewport
    UA = os.environ.get("UA", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

    # เปิดเบราว์เซอร์ แคปหน้าจอ
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
            context = await browser.new_context(viewport=VIEWPORT, user_agent=UA)
            page = await context.new_page()
            try:
                await page.goto(url, wait_until="networkidle", timeout=NAV_TIMEOUT_MS)
            except Exception:
                # ถ้าบางเว็บโหลดไม่จบ ลอง fallback เป็น load เฉยๆ
                await page.goto(url, wait_until="load", timeout=NAV_TIMEOUT_MS)

            # ปิดพวก cookie banner เบา ๆ (best effort)
            try:
                # กดปุ่มที่คาดว่าน่าจะเป็น consent
                for text in ["Accept all", "I agree", "ยอมรับทั้งหมด", "ยอมรับ", "ตกลง"]:
                    buttons = await page.locator(f"button:has-text('{text}')").all()
                    if buttons:
                        await buttons[0].click(timeout=1500)
                        break
            except Exception:
                pass

            img_bytes = await page.screenshot(full_page=SS_FULLPAGE)
            await context.close()
            await browser.close()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"screenshot failed: {e}")

    # ส่งเข้าพยากรณ์
    try:
        label, probs, best = predict_image_bytes(img_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"predict failed: {e}")

    latency_ms = int((time.perf_counter() - t0) * 1000)

    # ส่งภาพตัวอย่างกลับเป็น data URL ให้หน้าเว็บพรีวิวได้
    b64 = base64.b64encode(img_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{b64}"

    return {
        "label": label,
        "confidences": probs,
        "best_confidence": best,
        "latency_ms": latency_ms,
        "preview_data_url": data_url,
        "url": url
    }
