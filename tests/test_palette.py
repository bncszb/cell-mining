"""The tissue palettes, checked rather than eyeballed.

Nine categories is past where a categorical palette stays comfortably
separable, so the two palettes were searched for rather than chosen, and the
numbers that justify them are asserted here: lose one and the search has to be
run again, not the colours nudged by hand.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from cell_mining.reports import style

#: Machado 2009, severity 1.0: how a dichromat's cones see an sRGB colour.
DICHROMACIES = {
    "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}

#: OKLab distance x100 two colours must keep: full colour vision, then a
#: dichromat's. The second is lower because no nine-colour set clears the first.
NORMAL_FLOOR, CVD_FLOOR = 15.0, 8.0


def _linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _rgb(hex_: str) -> np.ndarray:
    h = hex_.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)])


def _oklab(rgb: np.ndarray) -> np.ndarray:
    r, g, b = _linear(rgb)
    lms = np.array(
        [
            0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
            0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
            0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
        ]
    )
    l_, m_, s_ = np.cbrt(lms)
    return np.array(
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ]
    )


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm((_oklab(a) - _oklab(b)) * 100))


def _contrast(rgb: np.ndarray, bg: np.ndarray) -> float:
    lum = [float(np.dot([0.2126, 0.7152, 0.0722], _linear(c))) for c in (rgb, bg)]
    return (max(lum) + 0.05) / (min(lum) + 0.05)


PALETTES = {"light": (style.TISSUE_LIGHT, "#ffffff"), "dark": (style.TISSUE_DARK, "#1e2024")}


@pytest.mark.parametrize("mode", PALETTES)
def test_full_colour_vision_can_tell_every_pair_apart(mode: str) -> None:
    palette, _ = PALETTES[mode]
    worst = min(_distance(_rgb(a), _rgb(b)) for a, b in itertools.combinations(palette, 2))
    assert worst >= NORMAL_FLOOR, f"{mode}: closest pair is {worst:.1f} apart"


@pytest.mark.parametrize("mode", PALETTES)
@pytest.mark.parametrize("kind", DICHROMACIES)
def test_a_dichromat_can_tell_every_pair_apart(mode: str, kind: str) -> None:
    """Every pair, not just neighbours: any two tissues can land side by side
    in a scatter, so there is no ordering to lean on."""
    palette, _ = PALETTES[mode]
    seen = [np.clip(np.array(DICHROMACIES[kind]) @ _rgb(c), 0, 1) for c in palette]
    worst = min(_distance(a, b) for a, b in itertools.combinations(seen, 2))
    assert worst >= CVD_FLOOR, f"{mode}/{kind}: closest pair is {worst:.1f} apart"


@pytest.mark.parametrize("mode", PALETTES)
def test_every_colour_stands_off_its_own_surface(mode: str) -> None:
    palette, surface = PALETTES[mode]
    worst = min(_contrast(_rgb(c), _rgb(surface)) for c in palette)
    assert worst >= 1.7, f"{mode}: faintest colour is {worst:.2f}:1 against {surface}"


def test_the_dark_palette_is_its_own_choice_not_the_light_one() -> None:
    """Flipping a palette for dark mode is what the searches were run to avoid."""
    assert not set(style.TISSUE_LIGHT) & set(style.TISSUE_DARK)
