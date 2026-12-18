"""Regenerates tray/pensieve.ico from pensieve_logo.png. Needs Pillow: py tray/make_icon.py

The logo is white on transparent, so it sits on a dark tile to stay visible on light backgrounds.
Up to 64 px only the cassette is drawn: the wordmark is unreadable at those sizes.
"""
import io
import struct
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SIZES = (16, 32, 48, 64, 128, 256)
TILE = (25, 24, 21, 255)  # --bg of the dark theme in static/index.html
CASSETTE = (57, 77, 462, 342)  # crop boxes in the 512x512 logo
FULL = (57, 77, 462, 452)


def render(logo: Image.Image, size: int) -> Image.Image:
    big = size * 8
    tile = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    ImageDraw.Draw(tile).rounded_rectangle((0, 0, big - 1, big - 1), radius=big * 0.18, fill=TILE)
    art = logo.crop(CASSETTE if size <= 64 else FULL)
    width = round(big * (0.88 if size <= 64 else 0.76))
    art = art.resize((width, round(width * art.height / art.width)), Image.LANCZOS)
    tile.alpha_composite(art, ((big - art.width) // 2, (big - art.height) // 2))
    return tile.resize((size, size), Image.LANCZOS)


def frame(img: Image.Image) -> bytes:
    """PNG for 256 px, BMP for the rest: .NET Framework and older shell code expect that layout."""
    buf = io.BytesIO()
    if img.width == 256:
        img.save(buf, "PNG", optimize=True)
        return buf.getvalue()
    img.save(buf, "ICO", sizes=[img.size], bitmap_format="bmp")
    return buf.getvalue()[22:]  # skip the header (6) and the only directory entry (16)


def main() -> None:
    logo = Image.open(ROOT / "pensieve_logo.png").convert("RGBA")
    frames = [frame(render(logo, s)) for s in SIZES]
    offset = 6 + 16 * len(SIZES)
    directory = struct.pack("<HHH", 0, 1, len(SIZES))
    for size, data in zip(SIZES, frames):
        directory += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    out = ROOT / "tray" / "pensieve.ico"
    out.write_bytes(directory + b"".join(frames))
    print(f"{out}: {out.stat().st_size} bytes, sizes {SIZES}")


if __name__ == "__main__":
    main()
