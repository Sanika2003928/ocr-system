# ============================================================
#  Project   : Optical Character Recognition (OCR) System
#  Author    : Sanika Namdev Bhutkar
#  College   : Shivaji University, Kolhapur
#  Degree    : B.Tech Computer Science Engineering (2021-2025)
#  Email     : sanikabhutkar3@gmail.com
#  LinkedIn  : linkedin.com/in/sanika-bhutkar-02626b330
#
#  What this project does:
#  Step 1 → Takes an image or PDF file as input
#  Step 2 → Preprocesses image (removes noise, sharpens text)
#  Step 3 → Extracts text using Tesseract OCR engine
#  Step 4 → Saves extracted text to a .txt file
#  Step 5 → Shows before/after images so you can see the result
# ============================================================


# ----- Import all libraries we need -----

import cv2           # OpenCV — reads images and processes them
import numpy as np   # NumPy — handles image as array of numbers
import pytesseract   # Python wrapper for Tesseract OCR engine
import os            # For file path and directory operations
import sys           # System operations
import matplotlib.pyplot as plt   # For showing images side by side


# ============================================================
#  TESSERACT PATH SETUP
#  Tesseract is the OCR engine — it must be installed separately
#  Windows: download from https://github.com/UB-Mannheim/tesseract/wiki
#  After installing, set the path below
# ============================================================

# Windows path — uncomment and update if needed:
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Linux / Mac — tesseract is found automatically (no path needed)


# ============================================================
#  PART 1 : Read the Image
# ============================================================

def read_image(image_path):
    """
    Reads an image from disk and returns two versions:
    - img_color  : original color image (BGR format)
    - img_gray   : grayscale version (black and white)

    Why grayscale?
    OCR works better on black and white images.
    Color information is not needed for reading text.
    """

    print(f"\n--- Step 1: Reading image ---")

    # Check if the file actually exists
    if not os.path.exists(image_path):
        print(f"  ERROR: File not found → {image_path}")
        print(f"  Make sure the image file is in the same folder as main.py")
        return None, None

    # Read the image using OpenCV
    # cv2.imread returns the image as a NumPy array (rows x columns x 3 colors)
    img_color = cv2.imread(image_path)

    if img_color is None:
        print(f"  ERROR: Could not read image. Check the file is not corrupted.")
        return None, None

    # Get image dimensions
    height, width = img_color.shape[:2]
    print(f"  Image loaded : {image_path}")
    print(f"  Size         : {width} x {height} pixels")

    # Convert color image to grayscale
    # cv2.COLOR_BGR2GRAY removes color and gives one channel
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    return img_color, img_gray


# ============================================================
#  PART 2 : Preprocess the Image
# ============================================================

def preprocess_image(img_gray):
    """
    Cleans and enhances the image to make text easier to read.

    Steps:
    1. Remove noise using Gaussian Blur
    2. Apply thresholding to make text pure black on white background
    3. Optional: deskew if image is tilted

    Returns a clean black-and-white image ready for OCR.
    """

    print(f"\n--- Step 2: Preprocessing image ---")

    # Step A: Remove noise with Gaussian Blur
    # (5, 5) is the kernel size — bigger = more blur
    # Blur smooths out small dots and noise before thresholding
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    print(f"  ✓ Noise removed with Gaussian Blur")

    # Step B: Adaptive Thresholding
    # Converts grayscale image to pure black and white
    # Each pixel becomes either 0 (black) or 255 (white)
    # Adaptive = calculates threshold locally for each area
    # This works well even when lighting is uneven in the image
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,                                # max value (white)
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,     # use Gaussian weighted average
        cv2.THRESH_BINARY,                  # output: black or white only
        11,                                 # block size (area to calculate threshold)
        2                                   # subtract this value from mean
    )
    print(f"  ✓ Adaptive thresholding applied")

    # Step C: Morphological cleanup
    # Removes tiny white dots (noise) that might confuse OCR
    kernel = np.ones((1, 1), np.uint8)
    cleaned = cv2.dilate(thresh, kernel, iterations=1)
    cleaned = cv2.erode(cleaned, kernel, iterations=1)
    print(f"  ✓ Morphological cleanup done")

    return cleaned


# ============================================================
#  PART 3 : Extract Text Using Tesseract OCR
# ============================================================

def extract_text(processed_img, language="eng"):
    """
    Sends the processed image to Tesseract OCR engine.
    Tesseract reads the image and returns the text it finds.

    language options:
    "eng"      = English
    "hin"      = Hindi
    "mar"      = Marathi
    "eng+hin"  = English + Hindi together

    Tesseract config:
    --oem 3  = use LSTM neural network (most accurate)
    --psm 6  = treat image as single block of text
    """

    print(f"\n--- Step 3: Extracting text with Tesseract OCR ---")

    # Build config string
    config = "--oem 3 --psm 6"

    try:
        # This sends the image to Tesseract and gets back the text
        text = pytesseract.image_to_string(
            processed_img,
            lang=language,
            config=config
        )

        # Remove extra whitespace from start and end
        text = text.strip()

        print(f"  ✓ Text extracted successfully")
        print(f"  Characters found : {len(text)}")
        print(f"  Words found      : {len(text.split())}")

        return text

    except Exception as e:
        print(f"  ERROR: {e}")
        print(f"  Make sure Tesseract is installed!")
        print(f"  Windows: https://github.com/UB-Mannheim/tesseract/wiki")
        print(f"  Linux  : sudo apt install tesseract-ocr")
        return ""


# ============================================================
#  PART 4 : Get Word Positions (Bounding Boxes)
# ============================================================

def get_word_boxes(processed_img):
    """
    Returns the position of every word found in the image.
    This lets us draw boxes around detected words.

    Returns list of word info dicts with keys:
    word, confidence, x, y, width, height
    """

    data = pytesseract.image_to_data(
        processed_img,
        output_type=pytesseract.Output.DICT
    )

    words = []
    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        conf = int(data["conf"][i])

        # Only include words with confidence > 60%
        if word and conf > 60:
            words.append({
                "word"      : word,
                "confidence": conf,
                "x"         : data["left"][i],
                "y"         : data["top"][i],
                "width"     : data["width"][i],
                "height"    : data["height"][i],
            })

    return words


# ============================================================
#  PART 5 : Draw Boxes Around Detected Words
# ============================================================

def draw_boxes(img_color, words):
    """
    Draws green rectangles around every detected word.
    This shows visually what Tesseract found.
    """

    img_copy = img_color.copy()   # don't modify the original

    for item in words:
        x = item["x"]
        y = item["y"]
        w = item["width"]
        h = item["height"]

        # Draw green rectangle around each word
        cv2.rectangle(
            img_copy,
            (x, y),           # top-left corner
            (x + w, y + h),   # bottom-right corner
            (0, 255, 0),      # green color in BGR
            2                  # line thickness
        )

    return img_copy


# ============================================================
#  PART 6 : Save Extracted Text to File
# ============================================================

def save_text(text, output_path="extracted_text.txt"):
    """
    Saves the extracted text to a .txt file.
    """

    import datetime

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 50 + "\n")
        f.write("  OCR EXTRACTION RESULT\n")
        f.write("  By: Sanika Namdev Bhutkar\n")
        f.write("  Shivaji University, Kolhapur\n")
        f.write("  B.Tech CSE 2021-2025\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Date : {datetime.datetime.now()}\n\n")
        f.write("EXTRACTED TEXT:\n")
        f.write("-" * 50 + "\n")
        f.write(text)
        f.write("\n" + "=" * 50 + "\n")

    print(f"\n  ✓ Text saved to: {output_path}")


# ============================================================
#  PART 7 : Show Images (Original vs Processed vs Boxes)
# ============================================================

def show_results(img_color, processed, boxed_img):
    """
    Shows three images side by side:
    1. Original image
    2. After preprocessing (black and white)
    3. With detected word boxes drawn on it
    """

    plt.figure(figsize=(15, 5))

    # Image 1 — Original
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
    plt.title("1. Original Image", fontsize=12, fontweight="bold")
    plt.axis("off")

    # Image 2 — After preprocessing
    plt.subplot(1, 3, 2)
    plt.imshow(processed, cmap="gray")
    plt.title("2. After Preprocessing", fontsize=12, fontweight="bold")
    plt.axis("off")

    # Image 3 — Detected words
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(boxed_img, cv2.COLOR_BGR2RGB))
    plt.title("3. Detected Words (green boxes)", fontsize=12, fontweight="bold")
    plt.axis("off")

    plt.suptitle(
        "OCR System — Sanika Namdev Bhutkar | Shivaji University",
        fontsize=10, color="gray"
    )
    plt.tight_layout()
    plt.savefig("ocr_result.png")
    print(f"  ✓ Result image saved: ocr_result.png")
    plt.show()


# ============================================================
#  MAIN PIPELINE : Image → Text
# ============================================================

def run(image_path, language="eng", show_images=True):
    """
    Runs the complete OCR pipeline on an image file.

    image_path  : path to your image (.png, .jpg, .jpeg, .bmp)
    language    : "eng"=English, "hin"=Hindi, "mar"=Marathi
    show_images : True = show the result images
    """

    print("\n" + "#" * 52)
    print("  OPTICAL CHARACTER RECOGNITION (OCR) SYSTEM")
    print("  By Sanika Namdev Bhutkar")
    print("  Shivaji University, Kolhapur | B.Tech CSE 2025")
    print("#" * 52)

    # Step 1: Read image
    img_color, img_gray = read_image(image_path)
    if img_color is None:
        return

    # Step 2: Preprocess
    processed = preprocess_image(img_gray)

    # Step 3: Extract text
    text = extract_text(processed, language=language)

    # Step 4: Print the extracted text
    print(f"\n--- Extracted Text ---")
    print("-" * 40)
    print(text if text else "No text found in image.")
    print("-" * 40)

    # Step 5: Get word boxes and draw them
    words = get_word_boxes(processed)
    print(f"\n  Words detected : {len(words)}")
    boxed_img = draw_boxes(img_color, words)

    # Step 6: Save text to file
    output_file = os.path.splitext(image_path)[0] + "_extracted.txt"
    save_text(text, output_file)

    # Step 7: Show result images
    if show_images:
        show_results(img_color, processed, boxed_img)

    print("\n" + "#" * 52)
    print("  OCR COMPLETE!")
    print(f"  Text saved to : {output_file}")
    print("#" * 52)

    return text


# ============================================================
#  Entry Point
# ============================================================

if __name__ == "__main__":

    # ── Change this to your image file name ──
    MY_IMAGE = "sample_image.png"

    # ── Change language if needed ──
    # "eng"     = English
    # "hin"     = Hindi
    # "mar"     = Marathi
    # "eng+hin" = English + Hindi
    MY_LANGUAGE = "eng"

    if os.path.exists(MY_IMAGE):
        run(MY_IMAGE, language=MY_LANGUAGE)
    else:
        print(f"\n  Image '{MY_IMAGE}' not found.")
        print(f"  Place any .png or .jpg image in this folder")
        print(f"  and update MY_IMAGE above.")
        print(f"\n  To test without an image, run:")
        print(f"  python test.py")