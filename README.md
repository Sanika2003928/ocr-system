# 🔍 Optical Character Recognition (OCR) System

**By Sanika Namdev Bhutkar**
B.Tech Computer Science Engineering — Shivaji University, Kolhapur (2021–2025)
📧 sanikabhutkar3@gmail.com | 🔗 [LinkedIn](https://linkedin.com/in/sanika-bhutkar-02626b330)

---

## 📌 What This Project Does

Takes an **image or scanned document** and automatically extracts all the text from it — like a smart scanner that can read!

**Full Pipeline:**

```
Image File (.png / .jpg)
      ↓
Read Image → color + grayscale versions
      ↓
Preprocess → remove noise, sharpen text
      ↓
Tesseract OCR → reads text from image
      ↓
Draw Boxes → show detected words
      ↓
Save Result → extracted_text.txt
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Main language |
| OpenCV | Read and preprocess images |
| Tesseract OCR | Extract text from images |
| pytesseract | Python connector for Tesseract |
| NumPy | Image as number arrays |
| Matplotlib | Show result images |

---

## 📂 Files in This Project

| File | What it does |
|------|-------------|
| `main.py` | Full OCR pipeline |
| `test.py` | Quick test — no image needed |
| `requirements.txt` | Python libraries to install |
| `README.md` | This file |

---

## 🚀 How to Run

### Step 1 — Install Tesseract OCR Engine
**Windows:** Download from https://github.com/UB-Mannheim/tesseract/wiki
Install with default settings. Remember the install path.

**Linux:**
```bash
sudo apt install tesseract-ocr
```

**Mac:**
```bash
brew install tesseract
```

### Step 2 — Install Python Libraries
```bash
pip install -r requirements.txt
```

### Step 3 — Test it works (no image needed)
```bash
python test.py
```

### Step 4 — Run on your own image
```bash
# Place any image as sample_image.png in this folder
python main.py
```

---

## 📊 Sample Output

```
####################################################
  OPTICAL CHARACTER RECOGNITION (OCR) SYSTEM
  By Sanika Namdev Bhutkar
  Shivaji University, Kolhapur | B.Tech CSE 2025
####################################################

--- Step 1: Reading image ---
  Image loaded : sample_image.png
  Size         : 800 x 600 pixels

--- Step 2: Preprocessing image ---
  ✓ Noise removed with Gaussian Blur
  ✓ Adaptive thresholding applied
  ✓ Morphological cleanup done

--- Step 3: Extracting text with Tesseract OCR ---
  ✓ Text extracted successfully
  Characters found : 342
  Words found      : 58

--- Extracted Text ---
This is the text that was found in the image...
--------------------------------------

  ✓ Text saved to: sample_image_extracted.txt
```

---

## 🔑 Key Concepts Used

**Grayscale** — removes color, makes image simpler for OCR

**Gaussian Blur** — smooths out noise before thresholding

**Adaptive Thresholding** — converts image to pure black/white. Works even with uneven lighting

**Tesseract OCR** — Google's open-source OCR engine. Uses LSTM neural network

**Bounding Boxes** — rectangles drawn around each detected word

**OEM 3** — uses LSTM neural network (most accurate mode)

**PSM 6** — tells Tesseract to treat image as a single block of text

---

## 🌐 Language Support

Change `MY_LANGUAGE` in `main.py`:
- `"eng"` — English
- `"hin"` — Hindi
- `"mar"` — Marathi
- `"eng+hin"` — English + Hindi together

---

## 🖼️ Supported Image Types
`.png` `.jpg` `.jpeg` `.bmp` `.tiff`

---

*Built as part of B.Tech CSE final year project — Shivaji University, Kolhapur*