"""Generate procedural realistic PNG textures for the Dual-Arm Sort & Flip scene.

Includes wood grain workbench, warehouse floor tiles, corrugated kraft cardboard
with logistics barcode labels, high-contrast TOP label for obj_bigbox, industrial
lid + red handle textures, and handover/shipping zone mats.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


TEX_DIR = Path(__file__).resolve().parent / "textures"


def _save_rgb(arr: np.ndarray, name: str) -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    img.save(TEX_DIR / name)


def make_wood_table(size: int = 512) -> None:
    """Warm natural oak workbench wood grain texture."""
    rng = np.random.default_rng(42)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)

    freq = 2.0 * np.pi / size
    warp = 6.0 * np.sin(x * freq * 2.0) + 3.0 * np.sin(y * freq * 5.0 + 1.1)
    grain = np.sin((y + warp) * 0.22) * 0.5 + 0.5
    fine = rng.normal(0.0, 0.04, (size, size))

    plank_idx = (y // 128).astype(int)
    plank_tint = np.array([0.0, 0.03, -0.02, 0.02])[plank_idx % 4]
    seam = ((y % 128) < 2).astype(np.float32) * (-0.18)

    t = np.clip(0.55 + 0.18 * grain + fine + plank_tint + seam, 0.0, 1.0)
    r = 132 + 46 * t
    g = 100 + 36 * t
    b = 68 + 26 * t
    _save_rgb(np.stack([r, g, b], axis=-1), "wood_table.png")


def make_floor_tiles(size: int = 512) -> None:
    """Clean neutral warehouse concrete/tile floor."""
    rng = np.random.default_rng(7)
    base = np.full((size, size, 3), [212.0, 216.0, 220.0], dtype=np.float32)
    base += rng.normal(0.0, 3.5, (size, size, 1))
    step = size // 4
    base[::step, :, :] -= 24
    base[:, ::step, :] -= 24
    _save_rgb(base, "floor_tiles.png")


def make_cardboard_parcel(
    name: str,
    base_rgb: tuple[int, int, int],
    stripe_rgb: tuple[int, int, int] | None = None,
    tape_rgb: tuple[int, int, int] | None = None,
    add_barcode: bool = False,
    size: int = 256,
    seed: int = 10,
) -> None:
    """Corrugated parcel texture with ribs, optional strapping band, and barcode sticker."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)

    ribs = 5.5 * np.sin(x * 0.55)
    speckle = rng.normal(0.0, 4.5, (size, size))
    arr = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        arr[:, :, c] = base_rgb[c] + ribs + speckle

    border = 6
    arr[:border, :, :] *= 0.85
    arr[-border:, :, :] *= 0.85
    arr[:, :border, :] *= 0.85
    arr[:, -border:, :] *= 0.85

    if stripe_rgb is not None:
        c0, c1 = size // 2 - 22, size // 2 + 22
        arr[c0:c1, :, :] = np.array(stripe_rgb, dtype=np.float32) + speckle[c0:c1, :, None] * 0.5

    if tape_rgb is not None:
        t0, t1 = size // 2 - 10, size // 2 + 10
        arr[:, t0:t1, :] = 0.75 * np.array(tape_rgb, dtype=np.float32) + 0.25 * arr[:, t0:t1, :]

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    if add_barcode:
        draw = ImageDraw.Draw(img)
        # White logistics shipping barcode decal in corner
        bx0, by0, bx1, by1 = 18, 18, 108, 72
        draw.rectangle([bx0, by0, bx1, by1], fill=(242, 242, 238), outline=(40, 40, 40), width=2)
        cx = bx0 + 8
        bar_widths = [3, 1, 2, 4, 1, 2, 3, 1, 4, 2, 1, 3, 2, 4, 1, 2, 3]
        for idx, bw in enumerate(bar_widths):
            if cx + bw >= bx1 - 6:
                break
            if idx % 2 == 0:
                draw.rectangle([cx, by0 + 8, cx + bw, by1 - 16], fill=(20, 20, 20))
            cx += bw + 2
        draw.text((bx0 + 10, by1 - 14), "AIR-5058", fill=(25, 25, 25))

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    img.save(TEX_DIR / name)


def make_lid_plate(size: int = 256) -> None:
    """Industrial ribbed tote lid texture (light cool slate with molded reinforcement ribs)."""
    rng = np.random.default_rng(99)
    arr = np.full((size, size, 3), [176.0, 184.0, 194.0], dtype=np.float32)
    arr += rng.normal(0.0, 3.0, (size, size, 1))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Perimeter molded lip & cross ribs
    draw.rectangle([6, 6, size - 7, size - 7], outline=(95, 104, 116), width=10)
    draw.rectangle([26, 26, size - 27, size - 27], outline=(135, 144, 156), width=4)
    # Corner barcode tag
    draw.rectangle([24, 24, 104, 68], fill=(245, 245, 242), outline=(45, 45, 45), width=2)
    cx = 30
    for idx, bw in enumerate([3, 2, 1, 4, 2, 1, 3, 2, 3, 1, 2, 3, 2]):
        if idx % 2 == 0:
            draw.rectangle([cx, 30, cx + bw, 52], fill=(25, 25, 25))
        cx += bw + 2
    draw.text((32, 54), "LID-01", fill=(30, 30, 30))

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    img.save(TEX_DIR / "lid_plate.png")


def make_bigbox_top_label(size: int = 256) -> None:
    """High-contrast 'THIS SIDE UP' yellow-and-black shipping label + barcode for obj_bigbox."""
    img = Image.new("RGB", (size, size), (245, 205, 35))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, size - 11, size - 11], outline=(25, 25, 25), width=8)

    for cx in (size // 3, 2 * size // 3):
        draw.polygon(
            [(cx, 34), (cx - 26, 86), (cx - 11, 86), (cx - 11, 148),
             (cx + 11, 148), (cx + 11, 86), (cx + 26, 86)],
            fill=(25, 25, 25),
        )
    draw.rectangle([40, 162, size - 40, 178], fill=(25, 25, 25))
    # Mini barcode strip along bottom of label
    cx = 46
    for idx, bw in enumerate([4, 2, 3, 5, 2, 3, 4, 2, 5, 3, 2, 4, 3, 2, 4, 3, 2, 4]):
        if cx + bw >= size - 46:
            break
        if idx % 2 == 0:
            draw.rectangle([cx, 188, cx + bw, 224], fill=(20, 20, 20))
        cx += bw + 4
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((76, 228), "THIS SIDE UP", fill=(25, 25, 25), font=font)

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    img.save(TEX_DIR / "bigbox_top_label.png")


def make_zone_mat(
    name: str,
    bg_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    striped: bool = False,
    size: int = 256,
) -> None:
    """Industrial floor/table zone mat texture."""
    img = Image.new("RGB", (size, size), bg_rgb)
    draw = ImageDraw.Draw(img)

    if striped:
        bw = 22
        for offset in range(-size, size * 2, 36):
            draw.polygon(
                [(offset, 0), (offset + 18, 0), (offset + 18 - size, size), (offset - size, size)],
                fill=border_rgb,
            )
        draw.rectangle([bw, bw, size - bw, size - bw], fill=bg_rgb)
        draw.rectangle([bw, bw, size - bw, size - bw], outline=(40, 40, 40), width=4)
    else:
        draw.rectangle([8, 8, size - 9, size - 9], outline=border_rgb, width=14)
        mid = size // 2
        draw.line([(mid - 28, mid), (mid + 28, mid)], fill=border_rgb, width=4)
        draw.line([(mid, mid - 28), (mid, mid + 28)], fill=border_rgb, width=4)

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    img.save(TEX_DIR / name)


def generate_all() -> None:
    make_wood_table()
    make_floor_tiles()
    make_lid_plate()
    # Vivid crimson red handle on obj_lid for instant visual & HSV handle localization
    make_cardboard_parcel("lid_handle_red.png", base_rgb=(215, 36, 36), tape_rgb=(182, 26, 26), seed=11)
    # obj_cylinder: vivid cobalt blue canister
    make_cardboard_parcel("cyl_blue.png", base_rgb=(22, 96, 215), stripe_rgb=(32, 118, 230), seed=12)
    # obj_bar: vivid emerald green parcel
    make_cardboard_parcel("bar_green.png", base_rgb=(26, 168, 86), tape_rgb=(22, 138, 70), seed=13)
    # obj_bigbox: corrugated parcel with vivid purple logistics band + barcode decal
    make_cardboard_parcel(
        "bigbox_kraft.png",
        base_rgb=(162, 72, 185),
        stripe_rgb=(198, 152, 98),
        add_barcode=True,
        seed=14,
    )
    make_bigbox_top_label()
    make_zone_mat("zone_handover.png", bg_rgb=(220, 238, 232), border_rgb=(46, 160, 125), striped=False)
    make_zone_mat("zone_shipping.png", bg_rgb=(235, 232, 220), border_rgb=(230, 175, 25), striped=True)
    print(f"[generate_textures] Generated all textures in {TEX_DIR}")


if __name__ == "__main__":
    generate_all()
