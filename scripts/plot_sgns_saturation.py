"""Make the SGNS saturation figure and complete hub-control grid."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sgns_saturation as ex  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

OUT = ex.DEFAULT_OUTPUT
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]


def load_records(stage):
    return [
        row
        for path in sorted((OUT / stage).glob("*.json.gz"))
        for row in ex.read_json(path)["records"]
    ]


def mean_curve(rows, metric):
    groups = ex.grouped(rows, ("degree",))
    degrees = sorted(groups)
    values = [np.array([r[metric] for r in groups[d]]) for d in degrees]
    return (
        np.array([d[0] for d in degrees]),
        np.array([np.mean(v) for v in values]),
        np.array([np.min(v) for v in values]),
        np.array([np.max(v) for v in values]),
    )


def best_fits(rows):
    return [
        min(pair, key=lambda r: r["loss"])
        for pair in ex.grouped(rows, ("n", "s", "seed", "degree")).values()
    ]


def decorate(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.15, linewidth=0.5)


def peak_records(rows, keys, metric):
    return [
        {**dict(zip(keys, key)), **ex.peak(group, metric)}
        for key, group in ex.grouped(rows, keys).items()
    ]


def slope_bootstrap(peaks, covariates, repetitions=2000):
    """Resample graph seeds together across sizes, preserving paired dependence."""
    peaks = [r for r in peaks if r["qualifies"]]

    def regress(rows):
        x = np.array([[1] + [np.log(r[k]) for k in covariates] for r in rows])
        return np.linalg.lstsq(x, np.log([r["degree"] for r in rows]), rcond=None)[0]

    rng = np.random.default_rng(20261113)
    seeds = sorted({r["seed"] for r in peaks})
    samples = []
    for _ in range(repetitions):
        chosen = rng.choice(seeds, len(seeds), replace=True)
        samples.append(
            regress([r for seed in chosen for r in peaks if r["seed"] == seed])
        )
    return {
        "covariates": ["intercept"] + list(covariates),
        "estimate": regress(peaks).tolist(),
        "bootstrap_95_low": np.quantile(samples, 0.025, axis=0).tolist(),
        "bootstrap_95_high": np.quantile(samples, 0.975, axis=0).tolist(),
        "qualified_curves": len(peaks),
        "seed_clusters": len(seeds),
    }


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    small = ex.read_json(OUT / "calibration.json.gz")
    large = ex.read_json(OUT / "calibration_large.json.gz")
    global_rows = small["global"] + large["global"]
    mixed = [r for r in global_rows if r["kernel"] == "mixture"]
    local = [r for r in large["local"] if r["tau"] == 0.01]
    hubs, fits = load_records("hub"), load_records("fit")
    exact = [r for r in hubs if r["kernel"] == "geometric"]
    selected = best_fits(fits)
    global_peaks = peak_records(mixed, ("n", "seed"), "raw_norm")
    local_peaks = peak_records(local, ("n", "s", "seed"), "residual_norm")
    metrics = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "global_raw_scaling": slope_bootstrap(global_peaks, ("n",)),
        "local_residual_scaling": slope_bootstrap(local_peaks, ("n", "s")),
        "global_peaks": global_peaks,
        "local_peaks": local_peaks,
        "within_community_peak_fraction_range": [
            min(r["degree"] / r["s"] for r in local_peaks),
            max(r["degree"] / r["s"] for r in local_peaks),
        ],
    }
    ex.write_json(OUT / "figure_metrics.json", metrics)

    fig, axes = plt.subplots(2, 3, figsize=(14.1, 8.0))
    fig.subplots_adjust(
        left=0.065, right=0.985, bottom=0.12, top=0.91, wspace=0.29, hspace=0.43
    )
    fig.suptitle(
        "SGNS saturation depends on context mixing",
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )
    ax = axes[0, 0]
    for n, color in zip((128, 512, 2048, 8192), COLORS):
        rows = [r for r in mixed if r["n"] == n]
        d, y, lo, hi = mean_curve(rows, "centered_norm")
        ax.plot(d / n, y / n**0.25, color=color, label=f"n = {n:,}")
        ax.fill_between(d / n, lo / n**0.25, hi / n**0.25, color=color, alpha=0.10)
    p = np.linspace(0.0001, 0.9999, 600)
    ax.plot(
        p,
        (2 / np.pi) ** 0.25 * ex.occupancy_shape(p) ** 0.25,
        color="#333333",
        ls="--",
        lw=1.2,
        label="spectral approximation",
    )
    ax.axvline(small["analytic_peak_fraction"], color="#666666", ls=":", lw=1)
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc="upper right")
    decorate(
        ax,
        "A  Exact SGNS, mixed contexts",
        "degree / n",
        r"centered balanced norm / $n^{1/4}$",
    )

    ax = axes[0, 1]
    ns = sorted({r["n"] for r in global_peaks})
    for metric, color, label in (
        ("raw_norm", COLORS[0], "raw balanced norm"),
        ("centered_norm", "#777777", "centered norm"),
    ):
        peaks = peak_records(mixed, ("n", "seed"), metric)
        yy = [[r["degree"] for r in peaks if r["n"] == n] for n in ns]
        ax.errorbar(
            ns,
            np.mean(yy, axis=1),
            yerr=np.std(yy, axis=1, ddof=1),
            fmt="o-",
            ms=4,
            capsize=3,
            lw=1,
            color=color,
            label=label,
        )
    ax.plot(ns, 0.140208 * np.array(ns), "k:", label="0.1402 n")
    ax.set(xscale="log", yscale="log")
    ax.legend(frameon=False, loc="upper left")
    ax.text(
        0.97,
        0.07,
        "35/35 raw-norm curves\nhave qualifying peaks",
        transform=ax.transAxes,
        ha="right",
        fontsize=9,
    )
    decorate(
        ax, "B  Global pool: network-size scaling", "network size n", "peak degree"
    )

    ax = axes[0, 2]
    ss = [128, 256, 512]
    for j, (n, color) in enumerate(zip((1024, 2048, 4096), COLORS)):
        yy = [
            [r["degree"] for r in local_peaks if r["n"] == n and r["s"] == s]
            for s in ss
        ]
        ax.errorbar(
            np.array(ss) * (1 + 0.025 * (j - 1)),
            np.mean(yy, axis=1),
            yerr=np.std(yy, axis=1, ddof=1),
            fmt="o-",
            capsize=3,
            lw=1,
            ms=4,
            color=color,
            label=f"n = {n:,}",
        )
    ax.plot(ss, 0.140208 * np.array(ss), "k:", label="0.1402 s")
    ax.set(xscale="log", yscale="log", xticks=ss, xticklabels=ss)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, loc="upper left")
    ax.text(
        0.97,
        0.06,
        "45/45 qualifying peaks\nwithin-community component",
        transform=ax.transAxes,
        ha="right",
        fontsize=9,
    )
    decorate(
        ax, "C  Local pool: community-size scaling", "community size s", "peak degree"
    )

    for ax, rows, title, ylabel in (
        (axes[1, 0], exact, "D  Growing hub: exact optimum", "raw balanced norm"),
        (axes[1, 1], selected, "E  Growing hub: rank-16 SGNS", "raw balanced norm"),
    ):
        for n, color in zip(ex.NODES, COLORS):
            rr = [r for r in rows if r["n"] == n and r["s"] == 64]
            d, y, lo, hi = mean_curve(rr, "raw_norm")
            ax.plot(d, y, color=color, lw=1.6, label=f"n = {n}")
            ax.fill_between(d, lo, hi, color=color, alpha=0.12)
            if rows is selected:
                unstable = [r for r in rr if not r["stable"]]
                ax.scatter(
                    [r["degree"] for r in unstable],
                    [r["raw_norm"] for r in unstable],
                    color=color,
                    marker="x",
                    s=13,
                    linewidth=0.7,
                    alpha=0.55,
                )
        ax.set_xscale("log")
        ax.axvline(63, color="#777777", ls=":", lw=1)
        ax.legend(frameon=False, loc="upper right", title="s = 64", title_fontsize=9)
        decorate(ax, title, "hub degree (background fixed)", ylabel)
    axes[1, 0].text(
        0.03,
        0.07,
        "0/18 qualifying raw-norm peaks\nacross the full size grid",
        transform=axes[1, 0].transAxes,
        fontsize=9,
    )
    axes[1, 1].text(
        0.03,
        0.07,
        "3/36 qualifying peaks; all at degree 2\n× = fit misses stability criterion",
        transform=axes[1, 1].transAxes,
        fontsize=8.5,
    )

    ax = axes[1, 2]
    for n, color in zip(ex.NODES, COLORS):
        rr = [r for r in exact if r["n"] == n and r["s"] == 64]
        d, y, lo, hi = mean_curve(rr, "community_cosine")
        ax.plot(d / 63, y, color=color, label=f"n = {n}")
        ax.fill_between(d / 63, lo, hi, color=color, alpha=0.12)
    ax.axvline(1, color="#777777", ls=":", lw=1)
    ax.axhline(0, color="#777777", lw=0.5)
    ax.set_xscale("log")
    ax.legend(frameon=False, loc="lower left", title="s = 64", title_fontsize=9)
    decorate(
        ax,
        "F  Hub alignment with its community",
        "hub degree / (s − 1)",
        "cosine to community centroid",
    )
    fig.text(
        0.065,
        0.025,
        "A–C: exact context mixtures (β = 0.5; C: τ = 0.01), five seeds. "
        "C: larger-pool follow-up. "
        "D–F: simple SBM background, geometric walk with mean lag 2; three seeds.\n"
        "Bands: seed range. Peak error bars: ±1 SD. "
        "E: lower-loss initialization per target; "
        "all initializations and the full n × s grid are in the companion figure/data.",
        fontsize=8.5,
        va="bottom",
        linespacing=1.5,
    )
    fig.savefig(OUT / "sgns_saturation.png", dpi=190)
    fig.savefig(OUT / "sgns_saturation.pdf")
    plt.close(fig)

    for metric in ("raw_norm", "centered_norm"):
        plot_hub_grid(hubs, fits, metric)
    print("Saved main figure, raw/centered hub grids, and figure_metrics.json")


def plot_hub_grid(hubs, fits, metric):
    label = "raw balanced norm" if metric == "raw_norm" else "globally centered norm"
    filename = "hub_grid" if metric == "raw_norm" else "hub_centered_grid"
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), sharex="col", sharey=True)
    fig.subplots_adjust(
        left=0.06, right=0.985, bottom=0.12, top=0.91, wspace=0.16, hspace=0.27
    )
    fig.suptitle(
        f"Fixed-background hub intervention: {label}",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    for row, s in enumerate(ex.COMMUNITIES):
        for col, n in enumerate(ex.NODES):
            ax = axes[row, col]
            for seed in ex.SEEDS:
                for kernel, color, linestyle in (
                    ("geometric", "#222222", "-"),
                    ("window10", "#888888", "--"),
                ):
                    rr = sorted(
                        [
                            r
                            for r in hubs
                            if r["n"] == n
                            and r["s"] == s
                            and r["seed"] == seed
                            and r["kernel"] == kernel
                        ],
                        key=lambda r: r["degree"],
                    )
                    ax.plot(
                        [r["degree"] for r in rr],
                        [r[metric] for r in rr],
                        color=color,
                        ls=linestyle,
                        lw=1.1,
                        alpha=0.6,
                        label=f"exact {kernel}" if seed == 0 else None,
                    )
                for start, color, linestyle in (
                    ("spectral", COLORS[0], "-"),
                    ("random", COLORS[1], ":"),
                ):
                    rr = sorted(
                        [
                            r
                            for r in fits
                            if r["n"] == n
                            and r["s"] == s
                            and r["seed"] == seed
                            and r["start"] == start
                        ],
                        key=lambda r: r["degree"],
                    )
                    ax.plot(
                        [r["degree"] for r in rr],
                        [r[metric] for r in rr],
                        color=color,
                        ls=linestyle,
                        lw=1,
                        alpha=0.6,
                        label=f"rank 16, {start} start" if seed == 0 else None,
                    )
                    unstable = [r for r in rr if not r["stable"]]
                    ax.scatter(
                        [r["degree"] for r in unstable],
                        [r[metric] for r in unstable],
                        marker="x",
                        s=11,
                        lw=0.65,
                        color=color,
                        alpha=0.6,
                    )
            ax.axvline(s - 1, color="#777777", ls=":", lw=0.7)
            ax.set_xscale("log")
            decorate(
                ax,
                f"n = {n}, s = {s}",
                "hub degree" if row else "",
                label if col == 0 else "",
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        fontsize=9,
    )
    fig.savefig(OUT / f"{filename}.png", dpi=180)
    fig.savefig(OUT / f"{filename}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
