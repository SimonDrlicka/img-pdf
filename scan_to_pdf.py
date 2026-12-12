#!/usr/bin/env python3
"""
Zoberie všetky obrázky z priečinka a spraví z nich "vybielené" PDF
(ako Adobe Scan): oreže podľa papiera, odstráni tiene, papier je biely, text čierny.
Strany sú zoradené podľa času odfotenia (EXIF), inak podľa času súboru.

Použitie:
    python scan_to_pdf.py                     # okno (GUI)
    python scan_to_pdf.py <priecinok> [-o vystup.pdf] [--mode gray|bw|color] [--no-crop]
"""
import argparse
import re
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # HEIC fotky z iPhonu
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC = True
except ImportError:
    HEIC = False

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"} | ({".heic", ".heif"} if HEIC else set())

EXIF_IFD, DATETIME_ORIGINAL, DATETIME = 0x8769, 36867, 306


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def capture_time(path: Path) -> datetime:
    """Čas odfotenia z EXIF; ak chýba, čas poslednej úpravy súboru."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            raw = exif.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME)
        if raw:
            return datetime.strptime(str(raw).strip("\x00 ")[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def sort_key(p: Path):
    return (capture_time(p), natural_key(p))  # pri rovnakom čase (sekvenčné fotenie) rozhodne názov


def load_image(path: Path) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # správna rotácia z mobilu
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Zoradí 4 rohy: ľavý horný, pravý horný, pravý dolný, ľavý dolný."""
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_paper(img: np.ndarray) -> np.ndarray | None:
    """Nájde 4 rohy papiera (v súradniciach originálu), alebo None."""
    h, w = img.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_total = small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        area = cv2.contourArea(c)
        if area < 0.2 * area_total:  # príliš malé, papier to nebude
            break
        if area > 0.98 * area_total:  # okraj celej fotky, nie papier
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx.reshape(4, 2) / scale)
    return None


def crop_to_paper(img: np.ndarray, log=print) -> np.ndarray:
    """Oreže a vyrovná perspektívu podľa papiera; ak ho nenájde, vráti originál."""
    corners = find_paper(img)
    if corners is None:
        log("    papier sa nenašiel, ponechávam celý obrázok")
        return img
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 50 or height < 50:  # degenerovaný štvoruholník
        return img
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    m = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, m, (width, height), flags=cv2.INTER_CUBIC)


def flatten_background(channel: np.ndarray) -> np.ndarray:
    """Vydelí kanál odhadom pozadia -> odstráni tiene a nerovnomerné osvetlenie."""
    h, w = channel.shape
    k = max(15, (min(h, w) // 30) | 1)  # nepárna veľkosť jadra podľa rozlíšenia
    bg = cv2.morphologyEx(channel, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(bg, 21)
    bg = np.maximum(bg, 1)  # guard proti deleniu nulou
    return np.clip(channel.astype(np.float32) / bg * 255, 0, 255).astype(np.uint8)


def levels(img: np.ndarray, black: int = 60, white: int = 225) -> np.ndarray:
    """Roztiahne kontrast: všetko nad `white` -> biela, pod `black` -> čierna."""
    lut = np.clip((np.arange(256) - black) * 255.0 / (white - black), 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def whiten(img: np.ndarray, mode: str) -> np.ndarray:
    if mode == "color":
        out = cv2.merge([flatten_background(c) for c in cv2.split(img)])
        return cv2.cvtColor(levels(out), cv2.COLOR_BGR2RGB)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flat = flatten_background(gray)
    if mode == "bw":
        return cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 15)
    return levels(flat)


def build_pdf(folder: Path, output: Path | None = None, mode: str = "gray", crop: bool = True,
              dpi: int = 200, quality: int = 85, log=print) -> Path:
    if not folder.is_dir():
        raise ValueError(f"Priečinok neexistuje: {folder}")
    files = sorted((p for p in folder.iterdir() if p.suffix.lower() in EXTS), key=sort_key)
    if not files:
        raise ValueError(f"V priečinku {folder} nie sú žiadne obrázky.")

    output = output or folder.with_suffix(".pdf")
    pages = []
    for i, f in enumerate(files, 1):
        log(f"[{i}/{len(files)}] {f.name}")
        img = load_image(f)
        if crop:
            img = crop_to_paper(img, log)
        page = Image.fromarray(whiten(img, mode))
        pages.append(page.convert("1") if mode == "bw" else page)

    extra = {} if mode == "bw" else {"quality": quality}  # bw ide cez CCITT, nie JPEG
    pages[0].save(output, "PDF", save_all=True, append_images=pages[1:], resolution=dpi, **extra)
    log(f"Hotovo: {output} ({len(pages)} strán)")
    return output


def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Sken do PDF")
    root.resizable(False, False)
    folder = tk.StringVar(value="Priečinok nie je vybraný")
    status = tk.StringVar(value="")
    frm = ttk.Frame(root, padding=16)
    frm.grid()

    def choose():
        d = filedialog.askdirectory(title="Vyber priečinok s fotkami")
        if d:
            folder.set(d)
            gen_btn.state(["!disabled"])

    def generate():
        src = Path(folder.get())
        out = filedialog.asksaveasfilename(title="Uložiť PDF ako", defaultextension=".pdf",
                                           initialdir=src.parent, initialfile=src.name + ".pdf",
                                           filetypes=[("PDF", "*.pdf")])
        if not out:
            return
        for b in (choose_btn, gen_btn):
            b.state(["disabled"])
        progress.start(12)

        def log(msg):
            root.after(0, status.set, msg.strip())

        def work():
            try:
                result = build_pdf(src, Path(out), log=log)
                root.after(0, done, None, result)
            except Exception as e:  # zobraz chybu v okne, nie v konzole
                root.after(0, done, e, None)

        threading.Thread(target=work, daemon=True).start()

    def done(err, result):
        progress.stop()
        for b in (choose_btn, gen_btn):
            b.state(["!disabled"])
        if err:
            status.set("Chyba")
            messagebox.showerror("Chyba", str(err))
        else:
            messagebox.showinfo("Hotovo", f"PDF uložené:\n{result}")

    choose_btn = ttk.Button(frm, text="1. Vybrať priečinok s fotkami", command=choose, width=34)
    choose_btn.grid(row=0, column=0, pady=(0, 4))
    ttk.Label(frm, textvariable=folder, foreground="gray", wraplength=320).grid(row=1, column=0, pady=(0, 12))
    gen_btn = ttk.Button(frm, text="2. Generovať PDF", command=generate, width=34)
    gen_btn.grid(row=2, column=0)
    gen_btn.state(["disabled"])
    progress = ttk.Progressbar(frm, mode="indeterminate", length=300)
    progress.grid(row=3, column=0, pady=(12, 4))
    ttk.Label(frm, textvariable=status, wraplength=320).grid(row=4, column=0)
    root.mainloop()


def main():
    if len(sys.argv) == 1:
        return run_gui()

    ap = argparse.ArgumentParser(description="Obrázky z priečinka -> vybielené PDF")
    ap.add_argument("folder", type=Path, help="priečinok s obrázkami")
    ap.add_argument("-o", "--output", type=Path, help="výstupné PDF (default: <priecinok>.pdf)")
    ap.add_argument("--mode", choices=["gray", "bw", "color"], default="gray",
                    help="gray = šedotónový sken (default), bw = čisto čiernobiely, color = farebný")
    ap.add_argument("--dpi", type=int, default=200, help="DPI zapísané do PDF (default 200)")
    ap.add_argument("--quality", type=int, default=85, help="JPEG kvalita pre gray/color (default 85)")
    ap.add_argument("--no-crop", action="store_true",
                    help="vypne automatické orezanie a vyrovnanie podľa papiera")
    args = ap.parse_args()
    try:
        build_pdf(args.folder, args.output, args.mode, not args.no_crop, args.dpi, args.quality)
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
