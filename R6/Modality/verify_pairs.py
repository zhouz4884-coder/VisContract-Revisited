"""Read exported JPEGs at 364x364 via a closed-vocabulary font test, independent of table text."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import argparse
import json

import numpy as np
from PIL import Image, ImageFont
import prepare_pairs as gen
import score_pairs as score


def down3(a):
    h, w = a.shape
    return a.astype(np.float32).reshape(h // 3, 3, w // 3, 3).mean(axis=(1, 3))


def template(font, text, width):
    # FreeType glyph coverage only. Do not call the page drawing function or use metadata as templates.
    mask, (x, y) = font.getmask2(text, mode="L", anchor="ls")
    coverage = np.asarray(mask, dtype=np.float32).reshape(mask.size[::-1])
    target = np.zeros((120, width), dtype=np.float32)
    y += 92
    a, b = max(0, y), max(0, x)
    h, w = min(120, y + coverage.shape[0]), min(width, x + coverage.shape[1])
    target[a:h, b:w] = coverage[a-y:h-y, b-x:w-x]
    return down3(target)


def recognize(images, font, vocabulary, width):
    ref = np.stack([template(font, v, width) for v in vocabulary]).reshape(len(vocabulary), -1)
    ref /= np.linalg.norm(ref, axis=1)[:, None]
    query = np.stack(images).reshape(len(images), -1)
    query /= np.linalg.norm(query, axis=1)[:, None]
    scores = query @ ref.T
    win = np.argmax(scores, axis=1)
    top = np.partition(scores, -2, axis=1)[:, -2:]
    gap = top[:, 1] - top[:, 0]
    print(len(win), "cells against", len(vocabulary), "templates; minimum cosine", float(top[:, 1].min()),
          "minimum margin", float(gap.min()))
    gen.check(np.all(gap > 0) and np.all(top[:, 1] > .99), "Ambiguous raster")
    return [vocabulary[i] for i in win]


def verify(font_path=None):
    font = ImageFont.truetype(str(gen.font_file(font_path)), 96, layout_engine=ImageFont.Layout.BASIC)
    words, values = [], []
    with ZipFile(score.ZIP) as z:
        gen.check(z.testzip() is None and set(z.namelist()) ==
                  {f"{i}.jpg" for i in range(64)} | {"index.json"}, "Invalid archive")
        for i in range(64):
            with Image.open(BytesIO(z.read(f"{i}.jpg"))) as im:
                gen.check(im.format == "JPEG" and im.mode == "RGB" and im.size == (1092,1092), "Image format")
                ink = 255 - down3(np.asarray(im.convert("L")))
            for j in range(8):
                y = 20 + 40 * j
                words.append(ink[y:y+40, 66:163])
                values.append(ink[y:y+40, 240:298])
    found_words = recognize(words, font, sorted(score.WORDS), 291)
    found_values = recognize(values, font, [str(k) for k in range(100,1000)], 174)
    prompts = json.loads(score.DATA.read_bytes())
    for i, row in enumerate(prompts):
        sl = slice(i*8, i*8 + 8)
        lines = [f"{w}    {v}" for w, v in zip(found_words[sl], found_values[sl])]
        gen.check("\n".join(lines) == row["text"], "Image and text differ")
        target = row["q"].split("?")[0].split()[-1]
        value = found_values[sl][found_words[sl].index(target)]
        gen.check(score.score_id(row["qid"], value) == 1, "Image lookup failed")
    print("PASS 512 rendered rows and 64 paired lookups at 364x364")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path)
    verify(parser.parse_args().font)
