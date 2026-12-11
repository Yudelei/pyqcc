"""Plot an Xbar–R pair for consecutive batches of machined pins (synthetic data)."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from pyqcc import R, plot_control_chart, xbar


def main(output: Path) -> None:
    # Pin diameters in mm, in production order. Each row is one batch.
    calibration = [
        [12.02, 11.99, 12.01, 12.00],
        [11.98, 12.00, 11.99, 12.02],
        [12.01, 12.03, 11.99],
        [12.00, 11.98, 12.01, 11.99],
        [11.99, 12.01, 12.00, 12.02],
        [12.02, 12.00, 11.98],
        [11.99, 12.01, 12.02, 12.00],
        [12.00, 11.99, 11.98, 12.01],
    ]
    monitoring = [
        [12.01, 12.02, 12.00, 12.03],
        [12.02, 12.00, 12.02],
        [12.03, 12.04, 12.02, 12.05],
        [11.98, 12.08, 12.04, 12.03],
    ]
    means = xbar(calibration, newdata=monitoring, run_length=4)
    ranges = R(calibration, newdata=monitoring, run_length=4)

    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 8), layout="constrained"
    )
    plot_control_chart(
        means, ax=top, title="Mean pin diameter", xlabel="", ylabel="Mean (mm)"
    )
    plot_control_chart(
        ranges,
        ax=bottom,
        title="Within-batch range",
        xlabel="Batch",
        ylabel="Range (mm)",
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("xbar-r.png"))
    main(parser.parse_args().output)
