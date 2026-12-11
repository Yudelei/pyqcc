"""Generate high precision standard normal range moments for the Phase 1 tests.

Run from the project root with uv run scripts/reference_normal_range.py.
The first moment is twice E[max]. The second is integrated over x < y
against the joint density of the minimum and maximum. A uniform trapezoidal
grid in the original observation coordinates covers [-15, 15]. Using even
sample sizes keeps the symmetrized second-moment integrand smooth across the
diagonal. Compare two mesh widths to check the retained digits.

Min/max joint density: https://www.stat.purdue.edu/~dasgupta/orderstats.pdf#page=5
"""
# /// script
# requires-python = "==3.13.*"
# dependencies = ["mpmath==1.3.0"]
# ///

from mpmath import mp


def range_moments(n, step):
    half_width = 15 * step
    h = mp.mpf(1) / step
    grid = [i * h for i in range(-half_width, half_width + 1)]
    density = [h * mp.exp(-(x**2) / 2) / mp.sqrt(2 * mp.pi) for x in grid]
    density[0] /= 2
    density[-1] /= 2
    cdf = [mp.erfc(-x / mp.sqrt(2)) / 2 for x in grid]
    mean = 2 * n * mp.fsum(x * w * p ** (n - 1) for x, w, p in zip(grid, density, cdf))
    # Reflect (x,y) through (-y,-x) to halve the number of grid evaluations.
    second = mp.mpf(0)
    for i, (x, wx, px) in enumerate(zip(grid, density, cdf)):
        for j in range(i + 1, len(grid) - i):
            weight = 1 if i + j == len(grid) - 1 else 2
            second += (
                weight * wx * density[j] * (grid[j] - x) ** 2 * (cdf[j] - px) ** (n - 2)
            )
    sd = mp.sqrt(n * (n - 1) * second - mean**2)
    return mean, sd


if __name__ == "__main__":
    mp.dps = 50
    for n in [4, 10, 26, 52, 1000, 10**9]:
        coarse = range_moments(n, 24)
        fine = range_moments(n, 32)
        print(
            n,
            *(mp.nstr(x, 25) for x in fine),
            "mesh difference",
            *(mp.nstr(abs(a - b), 3) for a, b in zip(coarse, fine)),
            flush=True,
        )
