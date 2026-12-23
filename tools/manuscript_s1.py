"""Render Table S1 from the original aggregate posterior summaries."""

import csv
import sys

# FEV1/FVC differences in percentage points from the original early-TB fits.
# Each row gives (mean, lower 95% CrI, upper 95% CrI) for TB before ages 5 and 1.
SUMMARIES = (
    (
        "Core model",
        (-1.0872944129697446, -2.0580713791100034, -0.1434256313324315),
        (-1.55785307060865, -2.7827189411315003, -0.3504538557964687),
    ),
    (
        "Core + maternal HIV",
        (-1.0369472746024375, -2.0151624037869733, -0.0825046955469327),
        (-1.5002546607443987, -2.7479654279065646, -0.2775173363202172),
    ),
    (
        "Core + maternal smoking",
        (-1.0778657139889531, -2.055962875896028, -0.1275244226278358),
        (-1.5413955297269295, -2.7967617227725747, -0.3273901572614269),
    ),
    (
        "Core + birthweight",
        (-1.0044466998187147, -1.9657831414109015, -0.0738828217945957),
        (-1.4425193383601769, -2.664920565029268, -0.2332086374962871),
    ),
    (
        "Core + maternal HIV, maternal smoking, and birthweight",
        (-0.9511266287483644, -1.8852922845755176, -0.0158459341967841),
        (-1.3832298839588393, -2.5729553619822294, -0.1818525450995698),
    ),
)


def manuscript_rows():
    yield ["Adjustment", "First TB <5 years", "", "First TB <1 year", ""]
    yield [""] + ["Difference, pp (95% CrI)", "Attenuation from core"] * 2
    for index, (label, early, infancy) in enumerate(SUMMARIES):
        row = [label]
        for column, (mean, lower, upper) in enumerate((early, infancy), start=1):
            row.append(f"{mean:.2f} ({lower:.2f} to {upper:.2f})")
            core = SUMMARIES[0][column][0]
            row.append(f"{100 * (1 - abs(mean) / abs(core)):.1f}%" if index else "—")
        yield row


if __name__ == "__main__":
    csv.writer(sys.stdout).writerows(manuscript_rows())
