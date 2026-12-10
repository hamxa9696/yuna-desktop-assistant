"""Draw Yuna's face icon (atlas/ui/yuna.ico + yuna.png). Run: .venv\\Scripts\\python -m atlas.ui.make_icon"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent


def face(n: int = 1024) -> Image.Image:
    s = n / 100.0
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    # body: lilac radial gradient
    body = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    bd = ImageDraw.Draw(body)
    box = (8 * s, 20 * s, 92 * s, 98 * s)
    steps = 60
    for i in range(steps):
        t = i / (steps - 1)
        c = tuple(int(a + (b - a) * t) for a, b in zip((157, 140, 255), (246, 243, 255)))
        inset = t * 30 * s
        bd.ellipse((box[0] + inset * .7, box[1] + inset * .55, box[2] - inset * 1.3, box[3] - inset * 1.4), fill=c + (255,))
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).ellipse(box, fill=255)
    body.putalpha(mask)
    im.alpha_composite(body)
    d = ImageDraw.Draw(im)
    # sprout
    d.line((50 * s, 22 * s, 50 * s, 10 * s), fill=(87, 201, 154, 255), width=int(3.4 * s))
    d.ellipse((33 * s, 4 * s, 50 * s, 13 * s), fill=(110, 222, 170, 255))
    d.ellipse((50 * s, 1 * s, 69 * s, 11 * s), fill=(110, 222, 170, 255))
    # shine
    sh = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse((22 * s, 30 * s, 42 * s, 40 * s), fill=(255, 255, 255, 140))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(1.5 * s)))
    d = ImageDraw.Draw(im)
    # eyes
    for cx in (34, 66):
        d.ellipse(((cx - 10) * s, 48 * s, (cx + 10) * s, 71 * s), fill=(255, 255, 255, 255))
        d.ellipse(((cx - 7.5) * s, 51 * s, (cx + 7.5) * s, 70 * s), fill=(35, 29, 99, 255))
        d.ellipse(((cx - 5) * s, 53 * s, (cx + 0.5) * s, 59 * s), fill=(255, 255, 255, 255))
    # cheeks + smile
    blush = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    bdr = ImageDraw.Draw(blush)
    for cx in (20, 80):
        bdr.ellipse(((cx - 7) * s, 72 * s, (cx + 7) * s, 80 * s), fill=(255, 140, 190, 170))
    im.alpha_composite(blush.filter(ImageFilter.GaussianBlur(1.2 * s)))
    d.chord((43 * s, 70 * s, 57 * s, 82 * s), 0, 180, fill=(226, 85, 143, 255))
    return im


if __name__ == "__main__":
    big = face()
    big.resize((256, 256), Image.LANCZOS).save(HERE / "yuna.png")
    big.resize((256, 256), Image.LANCZOS).save(HERE / "yuna.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("saved", HERE / "yuna.ico")
