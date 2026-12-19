# Vein & Anemia AI — راهنمای راه‌اندازی و توسعه

پروژه شامل سه لایه است:

| لایه | مسیر | توضیحات |
|------|------|----------|
| **DSP** | `src/dsp/` | فیلترهای پیش‌پردازش تصویر (denoise, flat-field, CLAHE, Frangi, Gabor) و درگاه کیفیت (quality gate) |
| **بک‌اند** | `src/backend/` | FastAPI API که خط لوله DSP + AI را اجرا می‌کند |
| **فروانت** | `app/streamlit_app.py` | داشبورد Streamlit برای آپلود تصویر و نمایش نتایج |
| **AI** | `src/ai/` | مدل U-Net، پایه-line OpenCV، معیارهای ارزیابی |

---

## ۱. نصب وابستگی‌ها

```bash
# در ریشه پروژه
python -m venv .venv
.\.venv\Scripts\activate          # Windows
# source .venv/bin/activate       # macOS/Linux

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **نکته:** اگر Netzwerk 제한ی دارید و `scikit-image` یا `fastapi` نصب نشد، آنها را به صورت جداگانه نصب کنید:
> `python -m pip install scikit-image fastapi uvicorn streamlit`

---

## ۲. اجرای بک‌اند (FastAPI)

```bash
python scripts/start_backend.py
```

بک‌اند در `http://localhost:8000` اجرا می‌شود.

اندپوینت‌های اصلی:
- `GET /health` — بررسی سلامت سرور
- `GET /models` — لیست چک‌پوینت‌های موجود
- `POST /process` — آپلود تصویر و اجرای لوله DSP + AI (بازگشت JSON + تصاویر base64)
- `GET /process/sample` — اجرای لوله بر روی تصویر نمونه (برای تست)

مثال cURL:
```bash
curl -X POST "http://localhost:8000/process" \
  -F "file=@hand_vein.jpg" \
  -F "use_ai=true" \
  -F "vessel_channel=frangi"
```

---

## ۳. اجرای فروانت (Streamlit)

```bash
python scripts/start_frontend.py
```

فروانت در `http://localhost:8501` اجرا می‌شود.

---

## ۴. اجرای همزمان (هماکار)

**Windows:**
```bash
scripts/start_all.bat
```

**macOS / Linux:**
```bash
chmod +x scripts/start_all.sh
./scripts/start_all.sh
```

سپس مرورگر را باز کنید و به `http://localhost:8501` مراجعه کنید.

---

## ۵. ساختار جدیدی که اضافه شد

```
vein-anemia-ai/
├── app/
│   └── streamlit_app.py        # داشبورد Streamlit (فروانت)
├── data/
│   ├── raw_vein/               # تصاویر NIR خenei (gitignore)
│   ├── processed_vein/         # خروجی tensor .npz (gitignore)
│   ├── anemia/                 # دیتاست خون (gitignore)
│   └── sample_vein/            # تصاویر نمونه
├── models/                     # چک‌پوینت‌های U-Net (.pt / .pth)
├── results/                    # نمودارها و گزارش‌ها (gitignore)
├── scripts/
│   ├── start_backend.py        # راه‌اندازی FastAPI
│   ├── start_frontend.py       # راه‌اندازی Streamlit
│   ├── start_all.bat           # همزمان (Windows)
│   └── start_all.sh            # همزمان (Linux/macOS)
├── src/
│   ├── ai/
│   │   ├── __init__.py
│   │   ├── model.py            # معماری U-Net
│   │   ├── inference.py        # استنتاج مدل
│   │   ├── baseline.py         # پایه-line OpenCV
│   │   └── metrics.py          # Dice, IoU, Precision, Recall, F1
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── config.py           # پیکربندی
│   │   ├── pipeline.py         # لوله DSP + AI (оркеستراتور)
│   │   └── main.py             # FastAPI اپلیکیشن
│   └── dsp/                    # ( existed before )
│       ├── enhance.py
│       ├── quality_gate.py
│       ├── noise_sim.py
│       ├── check_dataset.py
│       └── export_manifest.py
├── notebooks/
├── .gitignore
├── README.md
├── SETUP.md                    # این فایل
├── requirements.txt
└── .env.example
```

---

## ۶. flujo کار (Workflow)

1. **آپلود تصویر** NIR شریان دست از طریق Froant یا API.
2. **دربارگ کیفیت:** تصاویر با کیفیت ضعیف وضعیت `REJECT` یا `WARN` می‌گیرند.
3. **DSP بهبود تصویر:** DeNoise → Flat-Field → CLAHE → Frangi/Gabor → Tensor 3کانال.
4. **AI segmentation:** U-Net (اگر چک‌پوینت باشد) و یا پایه-line OpenCV.
5. **خروجی:** Masک شریان، معیارهای کیفیت، تاخیر پردازش، و دانلود تصاویر نتیجه.

---

## ۷. آموزش مدل U-Net (گام بعدی)

در حال حاضر مدل U-Net با وزن‌های تصادفی initialize می‌شود (چون چک‌پوینت pedagógico موجود نیست). برای آموزش واقعی:

1. دیتاست NIR ش्रीयل دست را در `data/raw_vein/` قرار دهید.
2. `python -m src.dsp.export_manifest --export-processed` را اجرا کنید تا Tensor + Pseudo-mask ساخته شود.
3. یک स्कریپت آموزش در `src/ai/train.py` بنویسید که از `.npz`ها استفاده کند و وزن‌ها را در `models/` ذخیره کند.

---

## ۸. Disclaimer پزشکی

> این پروژه صرفاً برای **تحقیق و آموزش** است. **نه دستگاه پزشکی است** و نمی‌تواند خون faiblesse (anemia) یا هر بیماری دیگری را تشخیص دهد.

---

## ۹. contributors / مسئولیت‌ها

- **Telecom / DSP Engineer:** `src/dsp/` — کاهش نایز، اصلاح نور، فیلترهای tubulар، درگاه کیفیت.
- **AI / CV Engineer:** `src/ai/` و `src/backend/` — مدل U-Net، استنتاج، API، معیارها.
- **Full-End / UI Engineer:** `app/streamlit_app.py` — داشبورد، اتصال به API، نمایش نتایج.