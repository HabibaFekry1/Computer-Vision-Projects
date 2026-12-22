"""Scan one photo or a whole folder.

    python src/scan.py dataset/original                 -> results/*.png + results/scans.pdf
    python src/scan.py page.jpg --out my_scans --lang eng+ara

The PDF is searchable when Tesseract OCR is installed; otherwise it holds images only.
"""
import argparse
import io
import shutil
from pathlib import Path

import cv2
from PIL import Image
from pypdf import PdfReader, PdfWriter

from scanner import draw_corners, scan

DPI = 150


def has_ocr():
    return shutil.which("tesseract") is not None


def page_pdf(binary, lang="eng"):
    """One scan as PDF bytes, with an invisible text layer when OCR is available."""
    img = Image.fromarray(binary)
    if has_ocr():
        import pytesseract
        return pytesseract.image_to_pdf_or_hocr(img, extension="pdf", lang=lang, config=f"--dpi {DPI}")
    buf = io.BytesIO()
    img.convert("L").save(buf, "PDF", resolution=DPI)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="photo or folder of photos")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--lang", default="eng", help="Tesseract language, e.g. eng or eng+ara")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    kinds = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [a.input] if a.input.is_file() else sorted(p for p in a.input.iterdir() if p.suffix.lower() in kinds)
    if not files:
        raise SystemExit(f"No images found in {a.input}")

    pdf = PdfWriter()
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"SKIPPED  {f.name}: not a readable image")
            continue
        det, page, clean = scan(img)
        if page is None:
            print(f"FAILED   {f.name}: no page found")
            continue
        cv2.imwrite(str(a.out / f"{f.stem}_corners.jpg"), draw_corners(img, det.corners), [1, 80])
        cv2.imwrite(str(a.out / f"{f.stem}_flat.jpg"), page, [1, 85])
        cv2.imwrite(str(a.out / f"{f.stem}_scan.png"), clean)
        pdf.append(PdfReader(io.BytesIO(page_pdf(clean, a.lang))))
        print(f"{'CHECK' if det.warnings else 'OK':8} {f.name}: confidence {det.confidence:.2f} {'; '.join(det.warnings)}")
    if len(pdf.pages):
        pdf.write(a.out / "scans.pdf")
        print(f"Saved {len(pdf.pages)} page(s) to {a.out / 'scans.pdf'} ({'searchable' if has_ocr() else 'images only: Tesseract not found'})")


if __name__ == "__main__":
    main()
