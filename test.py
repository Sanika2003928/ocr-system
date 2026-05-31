# ============================================================
#  File      : test.py
#  Project   : Optical Character Recognition (OCR) System
#  Author    : Sanika Namdev Bhutkar
#  College   : Shivaji University, Kolhapur
#  B.Tech CSE 2021 - 2025
#
#  Run this FIRST to check everything is installed correctly.
#  No image file needed — creates a test image automatically.
#  Just run:  python test.py
# ============================================================

import cv2
import numpy as np
import pytesseract
import os

# Windows users — uncomment and update path if tesseract not found:
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


def create_test_image():
    """
    Creates a simple white image with black text on it.
    This way we can test OCR without needing a real image file.
    """

    # Create a white background image (300 pixels tall, 600 wide)
    img = np.ones((300, 600, 3), dtype=np.uint8) * 255

    # Write text on the image using OpenCV
    lines = [
        "Sanika Namdev Bhutkar",
        "Shivaji University Kolhapur",
        "B.Tech CSE 2021 - 2025",
        "OCR System Project Test",
        "OpenCV + Tesseract OCR",
    ]

    y = 50   # starting y position
    for line in lines:
        cv2.putText(
            img,
            line,
            (30, y),                     # position (x, y)
            cv2.FONT_HERSHEY_SIMPLEX,    # font style
            0.7,                          # font size
            (0, 0, 0),                    # color: black
            2,                            # thickness
            cv2.LINE_AA                   # smooth edges
        )
        y += 50   # move down for next line

    # Save this test image
    test_path = "test_image.png"
    cv2.imwrite(test_path, img)
    return test_path


def test_ocr():
    """
    Creates a test image → runs OCR → prints the extracted text.
    Checks if Tesseract is installed and working.
    """

    print()
    print("=" * 52)
    print("  TEST — OCR System")
    print("  Sanika Namdev Bhutkar")
    print("  Shivaji University, Kolhapur")
    print("=" * 52)

    # Step 1: Create test image
    print("\n  Creating test image with text...")
    test_image_path = create_test_image()
    print(f"  ✓ Test image created: {test_image_path}")

    # Step 2: Read the image
    img = cv2.imread(test_image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 3: Preprocess
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    # Step 4: Extract text
    print("\n  Running Tesseract OCR...")
    try:
        config = "--oem 3 --psm 6"
        text = pytesseract.image_to_string(thresh, config=config).strip()

        print()
        print("  ✓ OCR SUCCESSFUL! Tesseract is working.")
        print()
        print("  Extracted Text:")
        print("  " + "-" * 40)
        for line in text.split("\n"):
            if line.strip():
                print(f"  {line}")
        print("  " + "-" * 40)
        print()
        print("  ✓ Everything is working correctly!")
        print("  Next → place an image as sample_image.png")
        print("  Then run: python main.py")

    except Exception as e:
        print(f"\n  ❌ ERROR: {e}")
        print()
        print("  Tesseract is not installed or not found.")
        print("  Install it from:")
        print("  Windows : https://github.com/UB-Mannheim/tesseract/wiki")
        print("  Linux   : sudo apt install tesseract-ocr")
        print("  Mac     : brew install tesseract")
        print()
        print("  After installing, if still error on Windows, add this")
        print("  line at top of test.py:")
        print(r"  pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'")

    print("=" * 52)


# Run the test
test_ocr()