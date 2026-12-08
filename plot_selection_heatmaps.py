"""Plot TTransformer selection across stations with the shared global TLSTM mask.

Reads saved rolling_v1 masks only: no training, model loading or SHAP required.
Run from the project root with notebookvenv/bin/python plot_selection_heatmaps.py.
The earlier per-station top-three comparison is available with --layout top-models.
"""
import argparse
import ast
import hashlib
import io
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parent
PROTOCOL = "sagra_rolling_v1"
YEAR = "dataset_params_test_year"
SCORE = "root_mean_squared_error_valid"
METHOD = ["model_name", "selection_name"]
TSL = "TimeSelectionLayer"
MODELS = {"dense": "TFF", "lstm": "TLSTM", "tcn": "TTCN", "transformer": "TTransformer"}
VARIABLES = ("tmed", "tmax", "tmin", "hrmed", "hrmax", "hrmin", "rsg",
             "vvmed", "vvmax", "p", "target_et0")
VARIABLE_LABELS = ["TMED", "TMAX", "TMIN", "HRMED", "HRMAX", "HRMIN", "RSG",
                   "VVMED", "VVMAX", "P", r"$ET_0$"]
STATIONS = {
    "SAGRA_CastroVerde": ("CV", "Castro Verde"),
    "SAGRA_Estremoz": ("ES", "Estremoz"),
    "SAGRA_HerdadeLameiroes": ("HL", "Herdade Lameirões"),
    "SAGRA_HerdadeOuteiro": ("HO", "Herdade Outeiro"),
    "SAGRA_QuintaSaude": ("QS", "Quinta Saude"),
    "SAGRA_Serpa": ("SE", "Serpa"),
    "SAGRA_VianaAlentejo": ("VA", "Viana Alentejo"),
    "SAGRA_Vidigueira": ("VI", "Vidigueira"),
}
LOCAL_SEEDS = (123, 456, 789, 1011, 2025)
GLOBAL_SEEDS = (123, 456, 789)
YEARS = (2019, 2020, 2021, 2022)
FEATURE = re.compile(r"^([a-z0-9_]+) t-([1-9][0-9]*)$")
LOW_COLOUR, HIGH_COLOUR, UNAVAILABLE = "#2E3069", "#A6D08D", "#E6E6E6"


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def read_snapshot(path, include_masks, sources):
    """Hash the same bytes that are read, including during other running jobs."""
    payload = path.read_bytes()
    sources[str(path.resolve())] = sha256(payload)
    required = {"code", "protocol_version", "dataset", *METHOD, YEAR, "seed", SCORE}
    if include_masks:
        required |= {"tuning_code", "features", "selected_features",
                     "n_original_features", "n_selected_features", "percentage_retained"}
    frame = pd.read_csv(io.BytesIO(payload), usecols=lambda name: name in required)
    if missing := required - set(frame):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


def current_repetitions(tuning, repetitions, stations, years, seeds, models=None):
    """Keep current validation winners and require a balanced crossed design."""
    years, seeds = tuple(years), tuple(seeds)
    models = tuple(MODELS) if models is None else tuple(models)
    if not years or not seeds or len(years) != len(set(years)) or len(seeds) != len(set(seeds)):
        raise ValueError("Years and initialization identifiers must be nonempty and distinct")
    if not models or len(models) != len(set(models)) or set(models) - set(MODELS):
        raise ValueError("Request distinct supported TSL models")

    def eligible(frame):
        return frame[frame.selection_name.eq(TSL) & frame.model_name.isin(models)
                     & frame.dataset.isin(stations) & frame[YEAR].isin(years)].copy()

    tuning, repetitions = eligible(tuning), eligible(repetitions)
    for frame in (tuning, repetitions):
        if frame.empty or not frame.protocol_version.eq(PROTOCOL).all():
            raise ValueError("Expected nonempty revised rolling_v1 TSL results")
        if frame.code.duplicated().any():
            raise ValueError("Duplicate fit codes; reconcile the source results")
        if not np.isfinite(frame[SCORE]).all():
            raise ValueError("Non-finite validation RMSE")
    fold_keys = ["dataset", *METHOD, YEAR]
    # idxmin follows the same first-minimum rule as the forecasting exporter.
    winners = tuning.loc[tuning.groupby(fold_keys)[SCORE].idxmin()]
    expected = {(station, model, TSL, year)
                for station in stations for model in models for year in years}
    actual = set(winners[fold_keys].itertuples(index=False, name=None))
    if expected != actual:
        raise ValueError(f"Missing validation-selected TSL configurations: {sorted(expected - actual)}")
    current = repetitions.merge(
        winners[fold_keys + ["code"]].rename(columns={"code": "current_tuning_code"}),
        on=fold_keys, validate="many_to_one")
    current = current[current.tuning_code.eq(current.current_tuning_code)
                      & current.seed.isin(seeds)].copy()
    keys = [*fold_keys, "seed"]
    if current.duplicated(keys).any():
        raise ValueError("Duplicate station/model/year/initialization repetitions")
    expected_runs = {(*fold, seed) for fold in expected for seed in seeds}
    actual_runs = set(current[keys].itertuples(index=False, name=None))
    if expected_runs != actual_runs:
        missing = sorted(expected_runs - actual_runs)
        raise ValueError(f"Incomplete TSL repetitions: {len(missing)} missing fits; first: {missing[:5]}")
    return current.drop(columns="current_tuning_code").sort_values(keys).reset_index(drop=True)


def decode_masks(frame):
    """Check the variable/lag coordinates rather than assuming array ordering."""
    frame = frame.copy()
    for column in ("features", "selected_features"):
        frame[column] = frame[column].map(
            lambda value: ast.literal_eval(value) if isinstance(value, str) else list(value))
    for run in frame.itertuples():
        available, selected = set(run.features), set(run.selected_features)
        if len(available) != len(run.features) or len(selected) != len(run.selected_features):
            raise ValueError(f"Duplicate variable--lag names in {run.code}")
        if not available or not selected <= available:
            raise ValueError(f"Invalid selected subset in {run.code}")
        coordinates = []
        for feature in available:
            match = FEATURE.fullmatch(feature)
            if match is None or match[1] not in VARIABLES:
                raise ValueError(f"Unknown feature {feature!r} in {run.code}")
            coordinates.append((match[1], int(match[2])))
        length = max(lag for _, lag in coordinates)
        expected = {(variable, lag) for variable in VARIABLES for lag in range(1, length + 1)}
        if set(coordinates) != expected:
            raise ValueError(f"Incomplete historical input grid in {run.code}")
        if len(available) != run.n_original_features or len(selected) != run.n_selected_features:
            raise ValueError(f"Feature counts disagree with saved mask in {run.code}")
        if not np.isclose(100 * len(selected) / len(available), run.percentage_retained):
            raise ValueError(f"Retained percentage disagrees with saved mask in {run.code}")
    return frame


def model_summary(frame):
    summary = frame.groupby(["dataset", *METHOD], as_index=False).agg(
        validation_rmse_mean=(SCORE, "mean"), validation_rmse_sd=(SCORE, "std"),
        n_fits=("code", "size"), n_years=(YEAR, "nunique"), n_initializations=("seed", "nunique"),
        mean_retained_percent=("percentage_retained", "mean"),
        mean_active_inputs=("n_selected_features", "mean"))
    summary["model_label"] = summary.model_name.map(MODELS)
    return summary


def rank_models(frame, top_k):
    """Rank architectures by mean validation RMSE, never by test errors."""
    ranking = model_summary(frame).sort_values(
        ["dataset", "validation_rmse_mean", "model_name"]).reset_index(drop=True)
    ranking["rank"] = ranking.groupby("dataset").cumcount() + 1
    ranking["top_k"] = ranking["rank"].le(top_k)
    return ranking


def top_runs(frame, ranking):
    return frame.merge(ranking.loc[ranking.top_k, ["dataset", *METHOD, "rank"]],
                       on=["dataset", *METHOD], validate="many_to_one")


def selection_frequencies(runs, max_lag):
    """Count each shared mask once; absent lags contribute zero to usage frequency."""
    rows = []
    for key, group in runs.groupby(["dataset", *METHOD]):
        available = [set(features) for features in group.features]
        selected = [set(features) for features in group.selected_features]
        for variable in VARIABLES:
            for lag in range(max_lag, 0, -1):
                feature = f"{variable} t-{lag}"
                n_available = sum(feature in mask for mask in available)
                n_selected = sum(feature in mask for mask in selected)
                rank = {"rank": int(group["rank"].iloc[0])} if "rank" in group else {}
                rows.append({**dict(zip(["dataset", *METHOD], key)), **rank,
                    "model_label": MODELS[key[1]],
                    "variable": variable, "lag": lag, "feature": feature,
                    "n_fits": len(group), "n_available": n_available, "n_selected": n_selected,
                    "selection_frequency": n_selected / len(group),
                    "availability_frequency": n_available / len(group),
                    "selection_frequency_when_available": n_selected / n_available if n_available else np.nan,
                    "mask_scope": "shared_across_horizons_and_stations" if key[0] == "SAGRA_GLOBAL"
                                  else "shared_across_horizons"})
    return pd.DataFrame(rows)


def draw_panel(ax, frequencies, ranking, max_lag, scope, title=None):
    values = frequencies.pivot(index="variable", columns="lag", values="selection_frequency")
    availability = frequencies.pivot(index="variable", columns="lag", values="n_available")
    lags = list(range(max_lag, 0, -1))
    values, availability = (frame.reindex(index=VARIABLES, columns=lags).to_numpy()
                            for frame in (values, availability))
    cmap = colors.LinearSegmentedColormap.from_list(
        "saved_mask_frequency", [LOW_COLOUR, HIGH_COLOUR]).with_extremes(bad=UNAVAILABLE)
    mesh = ax.pcolormesh(np.ma.masked_where(availability == 0, values), cmap=cmap,
                        vmin=0, vmax=1, edgecolors="white", linewidth=.4)
    missing_columns = np.flatnonzero((availability == 0).all(axis=0))
    if len(missing_columns):
        ax.add_patch(Rectangle((0, 0), len(missing_columns), len(VARIABLES),
                              facecolor="none", edgecolor=".7", hatch="///", linewidth=0))
    ax.set_ylim(len(VARIABLES), 0)
    ax.set_yticks(np.arange(len(VARIABLES)) + .5, VARIABLE_LABELS, fontsize=9)
    ticks = [i for i, lag in enumerate(lags) if lag % 2 == 1]
    ax.set_xticks(np.array(ticks) + .5, [f"−{lags[i]}" for i in ticks], rotation=45, ha="right", fontsize=8)
    heading = title if title is not None else f"{scope} #{int(ranking['rank'])}: {ranking.model_label}"
    ax.set_title(f"{heading}\n"
                 f"{int(ranking.n_fits)} fits · {100-ranking.mean_retained_percent:.1f}% input reduction",
                 fontsize=11, pad=6)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mesh


def plot_fixed_overview(stations, local_summary, pooled_summary, frequencies, max_lag, output, dpi):
    """Show each local station once and the single pooled mask once."""
    local_label = local_summary.model_label.iloc[0]
    pooled_label = pooled_summary.model_label.iloc[0]
    panel_count = len(stations) + 1
    columns = min(3, panel_count)
    rows = math.ceil(panel_count / columns)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42}):
        # Wide panels and a single heading line leave the manuscript caption
        # to identify the models, colour scale and unavailable lags.
        fig = plt.figure(figsize=(4.0 * columns, 3.2 * rows), layout="constrained")
        fig.get_layout_engine().set(w_pad=.02, h_pad=.04, wspace=.01, hspace=.02)
        grid = fig.add_gridspec(rows, columns)
        for index, station in enumerate([*stations, "SAGRA_GLOBAL"]):
            ax = fig.add_subplot(grid[index // columns, index % columns])
            summary = pooled_summary.iloc[0] if station == "SAGRA_GLOBAL" else local_summary[
                local_summary.dataset.eq(station)].iloc[0]
            subset = frequencies[frequencies.dataset.eq(station)
                                 & frequencies.model_name.eq(summary.model_name)]
            letter = chr(ord("a") + index)
            if station == "SAGRA_GLOBAL":
                title = f"({letter}) Global"
            else:
                abbreviation, _ = STATIONS[station]
                title = f"({letter}) {abbreviation}"
            title += f" · {100-summary.mean_retained_percent:.1f}%"
            draw_panel(ax, subset, summary, max_lag, "", title=title)
            ax.set_title(title, fontsize=21, pad=8)
            ax.tick_params(axis="y", labelsize=17, labelleft=index % columns == 0, pad=5)
            # Keep endpoint labels inside each panel so they do not force wide
            # gaps between columns. A shared midpoint preserves the lag scale.
            labelled_lags = sorted({max_lag, max(1, max_lag // 2), 1}, reverse=True)
            ax.set_xticks([max_lag - lag + .5 for lag in labelled_lags],
                          [f"−{lag}" for lag in labelled_lags],
                          rotation=0, ha="center", fontsize=17)
            ax.get_xticklabels()[0].set_ha("left")
            ax.get_xticklabels()[-1].set_ha("right")
            ax.tick_params(axis="x", labelbottom=index // columns == rows - 1, pad=5)
            if station == "SAGRA_GLOBAL":
                ax.title.set_color("#14645E")
        files = []
        for suffix in ("pdf", "png"):
            path = output / f"selection_frequency_{local_label}_local_{pooled_label}_global.{suffix}"
            fig.savefig(path, dpi=dpi)
            files.append(path)
        plt.close(fig)
    return files


def plot_station(station, local_ranking, global_ranking, frequencies, max_lag, output, dpi):
    local = local_ranking[local_ranking.dataset.eq(station) & local_ranking.top_k]
    pooled = global_ranking[global_ranking.top_k]
    columns = [local, pooled] if station != "SAGRA_GLOBAL" else [pooled]
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig = plt.figure(figsize=(6.5 * len(columns), 2.7 * len(pooled) + 1.), layout="constrained")
        grid = fig.add_gridspec(len(pooled) + 1, len(columns), height_ratios=[1] * len(pooled) + [.28])
        axes = np.array([[fig.add_subplot(grid[row, column]) for column in range(len(columns))]
                         for row in range(len(pooled))])
        for column, ranking in enumerate(columns):
            for row, (_, model) in enumerate(ranking.iterrows()):
                subset = frequencies[frequencies.dataset.eq(model.dataset)
                                     & frequencies.model_name.eq(model.model_name)]
                scope = "Global" if model.dataset == "SAGRA_GLOBAL" else "Local"
                mesh = draw_panel(axes[row, column], subset, model, max_lag, scope)
        abbreviation, name = STATIONS[station] if station != "SAGRA_GLOBAL" else ("global", "Pooled model")
        fig.suptitle(f"{name}" + (f" ({abbreviation})" if station != "SAGRA_GLOBAL" else "")
                     + " — feature selection frequency", fontsize=15)
        bar = fig.colorbar(mesh, ax=axes.ravel().tolist(), shrink=.8, fraction=.023, pad=.02)
        bar.set_ticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
        bar.set_label("Selection frequency across fits", fontsize=10)
        footer = fig.add_subplot(grid[-1, :])
        footer.set_axis_off()
        footer.text(.5, .8, "Lag (days before the first forecast target)",
                    ha="center", va="center", fontsize=11, transform=footer.transAxes)
        footer.legend(handles=[Patch(facecolor=UNAVAILABLE, edgecolor=".7", hatch="///",
                                    label="Lag absent from every input window")],
                      loc="lower center", frameon=False, fontsize=9)
        files = []
        for suffix in ("pdf", "png"):
            path = output / f"selection_frequency_{abbreviation}.{suffix}"
            fig.savefig(path, dpi=dpi)
            files.append(path)
        plt.close(fig)
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=REPO / "results/SAGRA/rolling_v1")
    parser.add_argument("--output-dir", type=Path, help="Default: selection_frequency/fixed_models or selection_frequency for top-models")
    parser.add_argument("--layout", choices=("fixed-models", "top-models"), default="fixed-models")
    parser.add_argument("--local-model", choices=MODELS, default="transformer", help="Local model for fixed-models")
    parser.add_argument("--global-model", choices=MODELS, default="lstm", help="Pooled model for fixed-models")
    parser.add_argument("--top-k", type=int, choices=range(1, 5), default=3, help="Only used by top-models")
    parser.add_argument("--stations", nargs="+", choices=[v[0] for v in STATIONS.values()],
                        default=[v[0] for v in STATIONS.values()])
    parser.add_argument("--test-years", nargs="+", type=int, default=YEARS)
    parser.add_argument("--local-seeds", nargs="+", type=int, default=LOCAL_SEEDS)
    parser.add_argument("--global-seeds", nargs="+", type=int, default=GLOBAL_SEEDS)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    if len(args.stations) != len(set(args.stations)) or args.dpi <= 0:
        parser.error("Request distinct stations and a positive image resolution")
    stations = [station for station, (abbreviation, _) in STATIONS.items() if abbreviation in args.stations]
    root, sources = args.result_root, {}
    local_tuning = read_snapshot(root / "results.csv", False, sources)
    local_repetitions = read_snapshot(root / "seed_runs/results.csv", True, sources)
    global_tuning = read_snapshot(root / "global/tuning_results.csv", False, sources)
    global_repetitions = read_snapshot(root / "global/results.csv", True, sources)
    fixed = args.layout == "fixed-models"
    local = decode_masks(current_repetitions(local_tuning, local_repetitions, stations,
                                            args.test_years, args.local_seeds,
                                            models=(args.local_model,) if fixed else None))
    pooled = decode_masks(current_repetitions(global_tuning, global_repetitions, ["SAGRA_GLOBAL"],
                                             args.test_years, args.global_seeds,
                                             models=(args.global_model,) if fixed else None))
    if fixed:
        local_ranking, global_ranking = model_summary(local), model_summary(pooled)
        chosen = pd.concat([local, pooled], ignore_index=True)
    else:
        local_ranking, global_ranking = (rank_models(frame, args.top_k) for frame in (local, pooled))
        chosen = pd.concat([top_runs(local, local_ranking), top_runs(pooled, global_ranking)], ignore_index=True)
    max_lag = max(int(FEATURE.fullmatch(feature)[2]) for features in chosen.features for feature in features)
    frequencies = selection_frequencies(chosen, max_lag)
    default_output = REPO / "paper/images/selection_frequency"
    output = args.output_dir or (default_output / "fixed_models" if fixed else default_output)
    (output / "data").mkdir(parents=True, exist_ok=True)
    local_ranking.to_csv(output / ("data/local_model_summary.csv" if fixed else "data/local_model_rankings.csv"), index=False)
    global_ranking.to_csv(output / ("data/global_model_summary.csv" if fixed else "data/global_model_rankings.csv"), index=False)
    chosen.to_csv(output / "data/selected_runs.csv", index=False)
    frequencies.to_csv(output / "data/selection_frequencies.csv", index=False)
    images = []
    if fixed:
        images.extend(plot_fixed_overview(stations, local_ranking, global_ranking,
                                         frequencies, max_lag, output, args.dpi))
        print(f"Created fixed-model overview: {MODELS[args.local_model]} local / {MODELS[args.global_model]} global", flush=True)
    else:
        for station in [*stations, "SAGRA_GLOBAL"]:
            images.extend(plot_station(station, local_ranking, global_ranking, frequencies,
                                       max_lag, output, args.dpi))
            print(f"Created selection heatmaps: {station}", flush=True)
    manifest = {"protocol": PROTOCOL, "scope": "TSL only; Extra Trees and Constant excluded",
        "layout": args.layout,
        "model_selection": ({"local": args.local_model, "global": args.global_model, "criterion": "fixed by author"}
                            if fixed else "top models by mean validation RMSE"),
        "ranking": None if fixed else "mean validation RMSE of complete current repetitions; local per station, global pooled",
        "configuration_selection": "fold-specific minimum validation RMSE in tuning records",
        "top_k": None if fixed else args.top_k, "stations": stations, "test_years": args.test_years,
        "local_initializations": args.local_seeds, "global_initializations": args.global_seeds,
        "local_current_fits": len(local), "global_current_fits": len(pooled),
        "plotted_fits": len(chosen), "max_lag": max_lag,
        "frequency": "number of fits retaining the variable--lag pair divided by all fits of that model",
        "unavailable_lags": "zero within a fit; gray hatch when unavailable in every fit",
        "global_mask": ("one shared pooled mask, displayed once for all eight stations" if fixed else
                        "shared across stations; the same pooled top models appear in every station figure"),
        "horizons": "one shared mask counted once per fitted model, not once per forecast horizon",
        "source_sha256": sources, "script_sha256": sha256(Path(__file__).read_bytes()),
        "artifact_sha256": {str(path.relative_to(output)): sha256(path.read_bytes())
                            for path in [*images, *sorted((output / "data").glob("*.csv"))]}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    columns = ["dataset", "model_label", "n_fits", "mean_retained_percent", "validation_rmse_mean"]
    for summary in (local_ranking, global_ranking):
        print((summary if fixed else summary[summary.top_k])[columns].to_string(index=False))
    return frequencies


if __name__ == "__main__":
    main()
