"""Deterministic synthetic image dataset generator for immediate demo & testing."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class SampleImage:
    """Generated PNG image with category label and filename."""

    filename: str
    category: str
    png_bytes: bytes


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_concentric_rings(variant: int) -> Image.Image:
    palettes = [
        ((14, 24, 48), (56, 189, 248), (244, 114, 182)),
        ((20, 30, 56), (34, 211, 238), (192, 132, 252)),
        ((10, 20, 40), (96, 165, 250), (251, 146, 60)),
    ]
    bg, c1, c2 = palettes[variant % len(palettes)]
    img = Image.new("RGB", (224, 224), bg)
    draw = ImageDraw.Draw(img)
    cx, cy = 112 + (variant - 1) * 10, 112 + (variant - 1) * 6
    for idx, radius in enumerate(range(96, 12, -14)):
        color = c1 if idx % 2 == 0 else c2
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=color, width=6)
    return img


def _draw_diagonal_stripes(variant: int) -> Image.Image:
    palettes = [
        ((26, 46, 26), (74, 222, 128), (250, 204, 21)),
        ((20, 42, 34), (52, 211, 153), (163, 230, 53)),
        ((30, 52, 24), (134, 239, 172), (253, 224, 71)),
    ]
    bg, c1, c2 = palettes[variant % len(palettes)]
    img = Image.new("RGB", (224, 224), bg)
    draw = ImageDraw.Draw(img)
    spacing = 24 + variant * 4
    for offset in range(-224, 448, spacing):
        color = c1 if (offset // spacing) % 2 == 0 else c2
        draw.line((offset, 0, offset + 224, 224), fill=color, width=10)
    return img


def _draw_checker_grid(variant: int) -> Image.Image:
    palettes = [
        ((46, 16, 36), (244, 63, 94), (253, 186, 116)),
        ((52, 18, 42), (236, 72, 153), (251, 146, 60)),
        ((40, 20, 48), (251, 113, 133), (250, 204, 21)),
    ]
    bg, c1, c2 = palettes[variant % len(palettes)]
    img = Image.new("RGB", (224, 224), bg)
    draw = ImageDraw.Draw(img)
    cell = 28 + variant * 4
    for y in range(0, 224, cell):
        for x in range(0, 224, cell):
            if ((x // cell) + (y // cell)) % 2 == 0:
                draw.rectangle((x + 2, y + 2, x + cell - 2, y + cell - 2), fill=c1)
            else:
                draw.rectangle((x + 6, y + 6, x + cell - 6, y + cell - 6), outline=c2, width=3)
    return img


def _draw_starburst(variant: int) -> Image.Image:
    palettes = [
        ((30, 27, 75), (167, 139, 250), (248, 250, 252)),
        ((24, 24, 70), (129, 140, 248), (196, 181, 253)),
        ((38, 28, 82), (192, 132, 252), (224, 231, 255)),
    ]
    bg, c1, c2 = palettes[variant % len(palettes)]
    img = Image.new("RGB", (224, 224), bg)
    draw = ImageDraw.Draw(img)
    rays = 12 + variant * 4
    for i in range(rays):
        angle = (2 * math.pi * i) / rays
        x2 = 112 + int(105 * math.cos(angle))
        y2 = 112 + int(105 * math.sin(angle))
        color = c1 if i % 2 == 0 else c2
        draw.line((112, 112, x2, y2), fill=color, width=5)
    draw.ellipse((94, 94, 130, 130), fill=c2)
    return img


def generate_demo_dataset() -> list[SampleImage]:
    """Return 12 labeled synthetic images across 4 distinct visual categories."""
    generators = [
        ("rings", _draw_concentric_rings),
        ("stripes", _draw_diagonal_stripes),
        ("checkerboard", _draw_checker_grid),
        ("starburst", _draw_starburst),
    ]
    samples: list[SampleImage] = []
    for category, fn in generators:
        for variant in range(3):
            img = fn(variant)
            samples.append(
                SampleImage(
                    filename=f"{category}_{variant + 1}.png",
                    category=category,
                    png_bytes=_to_png_bytes(img),
                )
            )
    return samples


def generate_query_variant(category: str) -> SampleImage:
    """Generate a held-out query image belonging to one of the 4 demo categories."""
    mapping = {
        "rings": _draw_concentric_rings(5),
        "stripes": _draw_diagonal_stripes(5),
        "checkerboard": _draw_checker_grid(5),
        "starburst": _draw_starburst(5),
    }
    if category not in mapping:
        raise ValueError(f"Unknown demo category: {category}")
    return SampleImage(
        filename=f"query_{category}.png",
        category=category,
        png_bytes=_to_png_bytes(mapping[category]),
    )
