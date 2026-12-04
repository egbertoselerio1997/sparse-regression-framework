"""Generate the manuscript tables and vector artwork from archived results."""

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
import numpy as np


LABELS = {
    "direct_cat": "CatBoost, direct", "direct_forest": "Extra Trees, direct", "direct_elastic": "Elastic net, direct",
    "no_assays_fixed": "Assays masked", "hydraulic_assay": "Hydraulic regression", "inlet_only": "Inlet only",
    "own_assay": "Own assays, refitted", "no_cross": "Other assay masked", "persistence": "Persistence", "catboost": "CatBoost", "xgboost": "XGBoost",
    "extra_trees": "Extra Trees", "additive": "Additive spline", "lightgbm": "LightGBM",
    "tabicl": "TabICLv2", "elastic_net": "Elastic net", "seasonal": "Seasonal median",
}
TREES = ("catboost", "extra_trees", "xgboost")
METHOD = "hydraulic_assay"
DIRECT = ("direct_elastic", "direct_cat", "direct_forest")
SHARED = (METHOD, *TREES, *DIRECT)
COMPARED = (*SHARED, "persistence")
INFORMATION = ("inlet_only", "own_assay", METHOD)
ISMAILIA_ONLY = ("additive", "lightgbm", "tabicl", "elastic_net", "seasonal")
SITES = ("Ismailia plant", "UCI urban plant")
ANALYTES = (("BOD$_5$", "TSS"), ("BOD", "Suspended solids"))
LOCATIONS = (("Aerated", "Facultative", "Maturation"), ("Primary inlet", "Secondary inlet", "Discharge"))
INK, BLUE, ORANGE = "#233442", "#005B78", "#AA4F12"
MUTED, GRID = "#536572", "#DCE3E6"
STYLES = {
    METHOD: (BLUE, "o", "-"),
    "inlet_only": (ORANGE, "s", "--"),
    "own_assay": ("#786788", "P", ":"),
    "persistence": ("#766555", "D", ":"),
    "direct_elastic": ("#566449", "s", "-"), "direct_cat": ("#4A626D", "^", "-."),
    "direct_forest": ("#596F46", "D", ":"),
    "elastic_net": ("#566449", "s", "-"),
    "seasonal": ("#766555", "P", "-"),
    "tabicl": ("#66577A", "v", "-"),
    "lightgbm": ("#74695D", "^", "-"),
    "additive": ("#626F80", "D", "-"),
    "catboost": ("#4A626D", "^", "-."),
    "extra_trees": ("#596F46", "D", ":"),
    "xgboost": ("#7D7170", "v", "-."),
}
SHORT = {**LABELS, METHOD: "Hydraulic + assays"}
plt.rcParams.update({
    "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9EAEB7",
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6,
    "legend.frameon": False, "savefig.pad_inches": .09,
})


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["model"]: row for row in csv.DictReader(stream)}


def update_tables(path, tables):
    """Replace numerical rows while keeping the manuscript text and captions."""
    manuscript = path.read_text(encoding="utf-8")
    for identifier, rows in tables.items():
        pattern = rf"(\\label\{{tab:{identifier}\}}[^%]*?\\midrule)\s*.*?(?=\\bottomrule)"
        body = "\n" + "\n".join(" & ".join(row) + r" \\" for row in rows) + "\n"
        manuscript, count = re.subn(pattern, lambda m: m[1] + body, manuscript, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"Expected one table with label tab:{identifier}.")
    path.write_text(manuscript, encoding="utf-8")


def selected_settings(results):
    tuned = Path("results/tuned")
    choices = json.loads((results/"selection.json").read_text())
    rows = [(LABELS[METHOD], *(rf"{choices[site]['full']['alpha']:g}, {choices[site]['full']['horizon']:g} d, {choices[site]['full']['pooling']}" for site in ("holdout","external")))]

    def comparator_detail(options):
        if "depth" in options:
            detail = f"{options['depth']}, {options['rounds']}, {options['rate']:g}"
        elif "leaf" in options:
            detail = f"{options['leaf']}, {options['trees']}, {options['features']:g}"
        elif "knots" in options:
            detail = f"{options['knots']}, {options['alpha']:g}"
        elif "mix" in options:
            detail = f"{options['alpha']:g}, {options['mix']:g}"
        else:
            radius = options["month_radius"]
            detail = "Target month" if not radius else f"Target month and {radius} on each side"
        if "expanded" in options:
            detail += ", expanded" if options["expanded"] else ", compact"
        return detail

    comparator_choices = []
    for prefix in ("holdout", "external"):
        data = read(tuned / f"{prefix}_comparator_selected.csv")
        comparator_choices.append({name: comparator_detail(json.loads(row["settings"])) for name, row in data.items()})
    ismailia, urban = comparator_choices
    ismailia["tabicl"] = f"{read(tuned / 'holdout_selected.csv')['tabicl']['members']} ensemble members"
    for name in (*TREES, *ISMAILIA_ONLY):
        rows.append((LABELS[name], ismailia[name], urban.get(name, "---")))
    direct = json.loads((results/"direct_selection.json").read_text())
    for name in DIRECT:
        cells = []
        for site in ("holdout", "external"):
            spec = direct[site][name]["settings"]
            if name == "direct_cat":
                detail = f"{spec['depth']}, {spec['rounds']}, {spec['rate']:g}"
            elif name == "direct_forest":
                detail = f"leaf {spec['leaf']}, {spec['trees']} trees"
            else:
                detail = f"{spec['alpha']:g}, {spec['mix']:g}"
            cells.append(f"{detail}, {spec['horizon']:g} d")
        rows.append((label(name), *cells))
    return rows


def label(name):
    return LABELS[name]


def values(row, *columns):
    return tuple(f"{float(row[key]):.{precision}f}" for key, precision in columns)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def conceptual_framework(path):
    """Map the two information streams onto the terms of the concentration equation."""
    fig, ax = plt.subplots(figsize=(8.2, 5.25))
    ax.set(xlim=(0, 10), ylim=(0, 7))
    ax.axis("off")

    def panel(x, y, width, height, color, face, title, lines):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.06",
                                    facecolor=face, edgecolor=color, linewidth=1.2))
        ax.text(x+.18, y+height-.23, title, color=color, weight="bold", va="top", fontsize=11)
        for n, line in enumerate(lines):
            ax.text(x+.18, y+height-.74-.42*n, line, va="top", fontsize=9.6)

    def arrow(x, y, end_x, end_y):
        ax.annotate("", xy=(end_x, end_y), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.25))

    panel(.1, 4.95, 4.65, 1.9, BLUE, "#edf6f8", "Which inlet water is arriving?",
          ["Flow and travel volumes determine hydraulic age.",
           r"Average log inlet concentrations at two scenario",
           r"ages and their neighbours to obtain $A_{st}$."])
    panel(5.23, 4.95, 4.65, 1.9, ORANGE, "#fff4e9", "Which assays have returned?",
          [r"Keep samples collected by $t-d_j$ for analyte $j$.",
           "Weight older samples less and attenuate stale",
           "reports relative to the scheduled return date."])
    panel(.1, 2.95, 4.65, 1.32, BLUE, "#edf6f8", r"Inlet predictors  $\mathbf{x}_{st}$",
          ["Arrivals, inlet changes, flow and season", "plus temperature where measured."])
    panel(5.23, 2.95, 4.65, 1.32, ORANGE, "#fff4e9", r"Local assay predictors  $P,\ D$",
          ["Recent level and latest departure from that level", "for both BOD and solids at the same location."])
    for x in (2.43, 7.55):
        arrow(x, 4.86, x, 4.34)
        arrow(x, 2.87, x, 2.29)
    panel(.1, .13, 9.78, 2.1, INK, "#f2f4f5", "Estimate concentration at location s on date t",
          [r"$\widehat C_{sjt}=\exp\!\left[m_{sj}+v_{sj}(P_{sjt}+a_{sj}+\mathbf{u}_{sjt}^{\top}\mathbf{b}_{sj})\right]$",
           r"$\mathbf{u}$ collects inlet and assay predictors. The target's recent level supplies the starting value.",
           "Penalized slopes can vanish or be shared across locations. Intercepts and scales are local."])
    save(fig, path)


def graphical_abstract(path):
    fig, ax = plt.subplots(figsize=(7.5, 3.65))
    fig.subplots_adjust(left=.015, right=.985, bottom=.02, top=.99)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.text(.015, .92, "Sparse hydraulic regression", fontsize=15, weight="bold")
    nodes = ("Measured inlet", "Location 1", "Location 2", "Location 3")
    for i, name in enumerate(nodes):
        x = .017 + i * .252
        face = BLUE if i == 0 else "#EAF2F4"
        ax.add_patch(FancyBboxPatch((x, .68), .20, .13, boxstyle="round,pad=.01,rounding_size=.025",
                                    facecolor=face, edgecolor="none"))
        ax.text(x+.10, .745, name, ha="center", va="center", weight="bold",
                color="white" if i == 0 else BLUE)
        if i < 3:
            ax.annotate("", (x+.24, .745), (x+.21, .745),
                        arrowprops={"arrowstyle": "->", "color": MUTED})
    ax.text(.016, .565, "Prediction", color=BLUE, weight="bold")
    ax.text(.225, .565, "Compare current inlet measurements with expected arrivals.")
    ax.text(.016, .455, "Correction", color=BLUE, weight="bold")
    ax.text(.225, .455, "Estimate departures from recent BOD and solids at each location.")
    for x, title, lines in (
        (.016, "Ismailia lagoon plant", ("Design volumes  ·  489 test dates", "Aerated, facultative and maturation outlets")),
        (.52, "UCI urban plant", ("Assumed volumes  ·  55 test dates", "Settler inlets and final discharge")),
    ):
        ax.plot([x, x+.46], [.37, .37], color=GRID, lw=1.3)
        ax.text(x, .275, title, weight="bold", fontsize=11)
        ax.text(x, .175, lines[0], color=MUTED)
        ax.text(x, .065, lines[1], color=BLUE)
    save(fig, path)


def dot_panel(ax, models, numbers, precision):
    """Display magnitudes and exact values without implying a zero-based bar length."""
    y = np.arange(len(models))
    span = max(numbers) - min(numbers) or 1
    for row, name, value in zip(y, models, numbers):
        color, marker, _ = STYLES[name]
        ax.scatter(value, row, s=35, marker=marker, color=color, zorder=3)
        ax.annotate(f"{value:.{precision}f}", (value, row), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=color)
    ax.set_xlim(min(numbers)-.17*span, max(numbers)+.60*span)
    ax.set_ylim(len(models)-.45, -.55)
    ax.set_yticks(y, [SHORT[n] for n in models])
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y")


def benchmark_plot(path, datasets, baselines):
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 4.15), layout="constrained", sharex=True)
    for site, (ax, data, base) in enumerate(zip(axes, datasets, baselines)):
        pool = (*COMPARED, *ISMAILIA_ONLY) if site == 0 else COMPARED
        models = sorted(pool, key=lambda name: float(data[name]["score"]))
        for i, name in enumerate(models):
            updated = float(data[name]["score"])
            color = BLUE if name == METHOD else MUTED
            if name in base:
                initial = float(base[name]["score"])
                ax.plot([updated, initial], [i, i], color=GRID, lw=2, zorder=1)
                ax.scatter(initial, i, s=32, facecolor="white", edgecolor=ORANGE, zorder=2)
            ax.scatter(updated, i, s=32, color=color, zorder=3)
        ax.set_title(SITES[site], loc="left")
        ax.set_yticks(range(len(models)), [SHORT[n] for n in models])
        ax.set_ylim(len(models)-.45, -.55)
        ax.set_xlabel("Normalized discharge error")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=face,
                      markeredgecolor=edge, label=name) for face, edge, name in
               [("white", ORANGE, "Inlet only"), (MUTED, MUTED, "Returned assays available")]]
    fig.legend(handles=handles, loc="outside upper center", ncols=2)
    save(fig, path)


def contrast_plot(path, datasets):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.3), layout="constrained", sharey=True)
    models = INFORMATION
    for ax, site, rows, field in zip(axes, SITES, datasets, ("edge_error", "contrast")):
        dot_panel(ax, models, [float(rows[n][field]) for n in models], 4)
        ax.set_title(site, loc="left")
        ax.set_xlabel("Mean contrast error (log units)")
    save(fig, path)


def time_series(path, dates, arrays, site, *, daily=False):
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 3.65), sharey="row", sharex=True,
                             layout="constrained")
    for i, row in enumerate(axes):
        for ax, name in zip(row, ("inlet_only", METHOD, "persistence")):
            color, marker, _ = STYLES[name]
            measured, estimated = (arrays[k][:, -1, i] for k in ("observed", name))
            ax.scatter(dates, measured, s=5 if daily else 12, facecolor="#B1BAC0", edgecolor="none")
            if daily:
                ax.plot(dates, estimated, color=color, lw=.85)
            else:
                ax.scatter(dates, estimated, color=color, s=12, marker=marker, linewidths=0)
            mae = np.mean(abs(estimated-measured))
            ax.text(.03, .96, f"MAE {mae:.2f}", va="top", transform=ax.transAxes, fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6})
            ax.margins(x=.025, y=.16)
            ax.grid(axis="y")
            if i == 0:
                ax.set_title(SHORT[name], loc="left", color=color)
        row[0].set_ylabel(f"{ANALYTES[site][i]} (mg/L)")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=4)
    axes[-1, 0].xaxis.set_major_locator(locator)
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    save(fig, path)


def paired_errors(path, datasets, *, by_location):
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 4.75), layout="constrained")
    models = (METHOD, "inlet_only", "catboost", "extra_trees")
    for site, dataset in enumerate(datasets):
        for i, ax in enumerate(axes[site]):
            for j, name in enumerate(models):
                color, marker, style = STYLES[name]
                errors = dataset[name][:, :, i] - dataset["observed"][:, :, i]
                if by_location:
                    ax.scatter(np.arange(3)+(j-1.5)*.09, errors.mean(axis=0), s=31,
                               marker=marker, color=color, zorder=3)
                else:
                    ordered = np.sort(abs(errors[:, -1]))
                    ax.step(np.r_[0, ordered], np.arange(len(ordered)+1)/len(ordered),
                            where="post", color=color, ls=style, lw=1.4)
            ax.set_title(f"{SITES[site]}  ·  {ANALYTES[site][i]}", loc="left")
            ax.grid(axis="y")
            if by_location:
                ax.set_xticks(range(3), LOCATIONS[site])
                ax.set_xlim(-.4, 2.4)
                ax.axhline(0, color=MUTED, linewidth=.85)
                if i == 0:
                    ax.set_ylabel("Mean signed error (mg/L)")
            else:
                ax.set(xlabel="Absolute error (mg/L)", xlim=(0, None), ylim=(0, 1.025))
                ax.set_yticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
                if i == 0:
                    ax.set_ylabel("Test dates (%)")
    handles = [Line2D([], [], color=STYLES[n][0], marker=STYLES[n][1] if by_location else "",
                      ls="none" if by_location else STYLES[n][2], label=SHORT[n]) for n in models]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(models), fontsize=8)
    save(fig, path)


def timing_plot(path, datasets):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9), layout="constrained", sharey=True, sharex=True)
    y = np.arange(len(SHARED))
    for ax, site, rows in zip(axes, SITES, datasets):
        fit = [float(rows[n]["fit_seconds"]) for n in SHARED]
        total = [float(rows[n]["end_to_end_seconds"]) for n in SHARED]
        ax.hlines(y, fit, total, color=MUTED, linewidth=1.4)
        ax.scatter(total, y, s=64, facecolors="white", edgecolors=ORANGE, label="Fit and predict", zorder=2)
        ax.scatter(fit, y, s=17, color=BLUE, label="Fit", zorder=3)
        ax.set_yticks(y, [SHORT[n] for n in SHARED])
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_xlabel("Elapsed time (s, log scale)")
        ax.set_title(site, loc="left")
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside upper center", ncols=2, fontsize=8)
    save(fig, path)


def solids_diagnostics(path, datasets):
    rows = []
    for site, data in zip(SITES, datasets):
        observed = data["observed"][:, -1, 1]
        low, high = np.quantile(observed, [.1, .9])
        upper_dates = observed >= high
        for name in dict.fromkeys((*INFORMATION, *SHARED, "persistence")):
            pred = data[name][:, -1, 1]
            errors = pred - observed
            rows.append(dict(site=site, model=name, n=len(observed), observed_p10=low,
                             observed_p90=high, predicted_p10=np.quantile(pred, .1),
                             predicted_p90=np.quantile(pred, .9), bias=errors.mean(),
                             upper_n=upper_dates.sum(), upper_bias=errors[upper_dates].mean(),
                             absolute_error_p90=np.quantile(abs(errors), .9)))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    results = Path("results/monitoring")
    manuscript = Path("manuscript") if Path("manuscript/manuscript.tex").is_file() else results / "figures"
    manuscript.mkdir(parents=True, exist_ok=True)
    ismailia = read(results/"holdout_scores.csv")
    urban = read(results/"external_scores.csv")
    timing = [read(results/f) for f in ("training_times.csv","external_training_times.csv")]
    accuracy = (("score",4),("bod_mae",2),("tss_mae",2))
    config = json.loads((Path("results/assay")/"selection.json").read_text())
    def format_update(setting):
        return ", ".join(f"{setting[k]:g}" for k in ("tau","coupling","memory","noise"))

    if (manuscript / "manuscript.tex").is_file():
        update_tables(manuscript/"manuscript.tex", {
            "hyperparameters": selected_settings(results),
            "update_settings": [
                (label(n), *(format_update(config[site]["models"][n]) if n in config[site]["models"] else "---"
                             for site in ("holdout","external"))) for n in (*TREES, *ISMAILIA_ONLY)
            ],
            "benchmark": [(label(n), *values(ismailia[n],*accuracy), *values(urban[n],*accuracy)) for n in COMPARED],
            "controls": [(label(n), *values(ismailia[n],("score",4),("edge_error",4)),
                          *values(urban[n],("score",4),("contrast",4))) for n in (*INFORMATION, "no_cross", "no_assays_fixed")],
            "extended_benchmark": [(label(n), *values(ismailia[n],*accuracy)) for n in ISMAILIA_ONLY],
            "timing": [(label(n), *(v for rows in timing for v in values(rows[n],("fit_seconds",3),
                                                                       ("end_to_end_seconds",3)))) for n in SHARED],
        })

    with np.load(results/"holdout_predictions.npz") as data:
        ismailia_dates = data["dates"]
        a = dict(data)
    with np.load(results/"external_predictions.npz") as data:
        urban_dates = data["dates"]
        b = dict(data)

    solids_diagnostics(results/"final_solids_diagnostics.csv", (a, b))
    conceptual_framework(manuscript/"fig01_plant.pdf")
    graphical_abstract(manuscript/"graphical_abstract.pdf")
    benchmark_plot(manuscript/"fig02_benchmark.pdf", (ismailia, urban),
                   [read(results/f"{site}_baseline_scores.csv") for site in ("holdout", "external")])
    time_series(manuscript/"fig03_final_outlet.pdf",ismailia_dates,a,0,daily=True)
    time_series(manuscript/"fig04_urban_outlet.pdf",urban_dates,b,1)
    paired_errors(manuscript/"fig05_error_distributions.pdf",(a,b),by_location=False)
    contrast_plot(manuscript/"fig06_stage_contrasts.pdf", (ismailia, urban))
    paired_errors(manuscript/"fig07_outlet_bias.pdf",(a,b),by_location=True)
    timing_plot(manuscript/"fig08_computational_cost.pdf",timing)


if __name__ == "__main__":
    main()
