"""Build the 64 pairs from scratch. No source images, label files, or model outputs."""
from itertools import product
from pathlib import Path
from collections import Counter
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile, ZIP_STORED, ZipInfo
import argparse
import json
import os
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SEED = "VisContract/R6/modality/pair64/20261228/v1"
WORDS = ("Apple", "Berry", "Grape", "Guava", "Lemon", "Mango", "Olive", "Peach")
FONT_SHA = "b908e119ab3a02a34f5ebeb479a1dcbf5682e90cdbdb5c13d68bb55b4d423326"
PIXELS = 1092
LINE = 120
BASELINE = 152
FONT_SIZE = 96
INK = (17, 24, 32)
BG = (255, 255, 255)


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(b):
    return sha256(b).hexdigest()


def rank(*parts):
    return sha(("/".join((SEED, *map(str, parts)))).encode("ascii"))


def encode(rows):
    lines = [json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in rows]
    return ("[\n" + ",\n".join(lines) + "\n]\n").encode("utf-8")


def tables():
    # One target of every word at every row. The number stream is independent.
    targets = sorted(product(WORDS, range(8)), key=lambda t: rank("target", *t))
    numbers = sorted(range(100, 1000), key=lambda x: rank("number", x))
    for i, (word, row) in enumerate(targets):
        order = sorted((w for w in WORDS if w != word), key=lambda w: rank("order", i, w))
        order.insert(row, word)
        page = [f"{w}    {n:03d}" for w, n in zip(order, numbers[8*i:8*i+8], strict=True)]
        yield dict(id=str(i), index=i, text="\n".join(page), qid=f"pair64:{i:03d}",
                   q=f"What is the number for {word}? Reply with the number only.")


def font_file(path=None):
    candidates = [Path(path)] if path else [
        Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "DejaVuSansMono-Bold_0.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")]
    for f in candidates:
        if f.is_file() and sha(f.read_bytes()) == FONT_SHA:
            return f
    raise ValueError("Pass --font with the pinned DejaVu Sans Mono Bold")


def render(text, font):
    im = Image.new("RGB", (PIXELS, PIXELS), BG)
    draw = ImageDraw.Draw(im)
    lines = text.split("\n")
    check(len(lines) == 8 and all(len(x) == 12 for x in lines), "Malformed table")
    for j, line in enumerate(lines):
        width = int(font.getlength(line))
        check(width == 696, "Unexpected monospace metrics")
        where = ((PIXELS - width) // 2, BASELINE + j * LINE)
        box = draw.textbbox(where, line, font=font, anchor="ls")
        check(0 < box[0] < box[2] < PIXELS and 0 < box[1] < box[3] < PIXELS, "Clipping")
        draw.text(where, line, font=font, fill=INK, anchor="ls")
    out = BytesIO()
    im.save(out, format="JPEG", quality=100, subsampling=0, optimize=False, progressive=False)
    return out.getvalue()


def build(font_path=None):
    font = ImageFont.truetype(str(font_file(font_path)), FONT_SIZE, layout_engine=ImageFont.Layout.BASIC)
    rows = list(tables())
    bundle = BytesIO()
    index = []
    cells = Counter()
    all_values = set()
    with ZipFile(bundle, "w", compression=ZIP_STORED) as z:
        for i, row in enumerate(rows):
            names, values = zip(*(line.split("    ") for line in row["text"].splitlines()))
            check(set(names) == set(WORDS) and len(set(values)) == 8, "Repeated row")
            all_values.update(values)
            word = row["q"].split("for ")[1].split("?")[0]
            cells[word, names.index(word)] += 1
            image = render(row["text"], font)
            index.append(dict(id=row["id"], sha=sha(image)))
            z.writestr(ZipInfo(f"{i}.jpg"), image)
        z.writestr(ZipInfo("index.json"), encode(index))
    check(len(all_values) == 512 and cells == Counter(product(WORDS, range(8))), "Balance error")
    for key in ("qid", "text", "id"):
        check(len({r[key] for r in rows}) == 64, key)
    check(len({x["sha"] for x in index}) == 64, "Repeated image")
    return {"pair64.zip": bundle.getvalue(), "pair64.json": encode(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = build(args.font)
    for name, b in files.items():
        path = HERE / name
        if not path.exists() and not args.verify:
            with path.open("xb") as out:
                out.write(b)
        check(path.read_bytes() == b, "Rebuild differs from " + name)
        print(name, len(b), sha(b))


if __name__ == "__main__":
    main()
