"""Publication figures for revised SAGRA results and sequential patterns."""
import ast
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
import seaborn as sns


def _save(fig, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, bbox_inches='tight')
    plt.close(fig)


def figure2_rmse(results, extreme_output, common_output,
                 extreme_station='SAGRA_CastroVerde'):
    """Save separate horizontal RMSE boxplots, each starting at its minimum."""
    sns.set_theme(style='whitegrid', context='paper', font_scale=1.25)
    data = results.copy()
    data['method'] = data.model_name + ' / ' + data.selection_name
    extreme = data[data.dataset.eq(extreme_station)]
    if extreme.empty:
        extreme = data
        extreme_station = 'All available stations'
    fig, ax = plt.subplots(figsize=(11, max(3, .35 * extreme.method.nunique())),
                           constrained_layout=True)
    sns.boxplot(data=extreme, x='root_mean_squared_error', y='method',
                orient='h', ax=ax)
    ax.set(title=f'{extreme_station}: full range (all points retained)',
           xlabel='RMSE', ylabel='Method')
    ax.set_xlim(left=extreme.root_mean_squared_error.min())
    _save(fig, extreme_output)

    regular = data.copy()
    common = regular.loc[~regular.dataset.eq(extreme_station), 'root_mean_squared_error']
    if common.empty:
        common = regular.root_mean_squared_error
    upper = common.quantile(.99)
    fig, ax = plt.subplots(figsize=(11, max(5, .8 * regular.dataset.nunique())),
                           constrained_layout=True)
    sns.boxplot(data=regular, x='root_mean_squared_error', y='dataset',
                hue='method', orient='h', ax=ax)
    ax.set(xlim=(regular.root_mean_squared_error.min(), upper * 1.08),
           xlabel='RMSE', ylabel='Station',
           title='Common-scale comparison; full-range errors in separate figure')
    ax.legend(title='Method', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
    _save(fig, common_output)


def figure3_selection_frequency(long_selection, output):
    frequency = long_selection.groupby(['feature', 'model']).selected.mean().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9, max(5, .22 * len(frequency))))
    sns.heatmap(frequency, vmin=0, vmax=1, cmap='viridis', ax=ax,
                cbar_kws={'label': 'Selection frequency'})
    ax.set(xlabel='Model', ylabel='Variable-lag input', title='TSL stability across folds and seeds')
    _save(fig, output)


def figure_selection_mask(run, output):
    """Render a saved TSL mask without loading or running its model."""
    names = np.asarray(run.features)
    variables = list(dict.fromkeys(name.rsplit(' t-', 1)[0] for name in names))
    length = int(run.dataset_params_seq_len)
    mask = np.isin(names, run.selected_features).reshape(length, len(variables)).T
    fig, ax = plt.subplots(figsize=(max(10, length / 2), 5), constrained_layout=True)
    sns.heatmap(mask, ax=ax, vmin=0, vmax=1, cbar=False,
                yticklabels=variables, xticklabels=range(length, 0, -1))
    ax.set(xlabel='Days before first target day', ylabel='Variable',
           title=f'{run.dataset} | {run.model_name} / {run.selection_name} | '
                 f'test {int(run.dataset_params_test_year)}')
    _save(fig, output)


def figure4_shap(feature_filter, output, title='TSL → SHAP retained inputs'):
    importance_column = ('training_mean_absolute_shap'
        if 'training_mean_absolute_shap' in feature_filter
        else 'validation_mean_absolute_shap')
    data = feature_filter.sort_values(importance_column, ascending=False).head(25)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = np.where(data.shap_retained, '#2878B5', '#B9C6D0')
    ax.barh(data.feature[::-1], data[importance_column][::-1], color=colors[::-1])
    ax.set(xlabel='Mean |SHAP| on training data', ylabel='', title=title)
    _save(fig, output)


def figure5_pattern_timelines(patterns, output, top_n=12):
    data = patterns[~patterns.contradiction].nlargest(top_n, 'combined_score').copy()
    fig, ax = plt.subplots(figsize=(11, max(5, .55 * len(data))))
    for row_index, row in enumerate(data.itertuples()):
        pattern = ast.literal_eval(row.pattern) if isinstance(row.pattern, str) else row.pattern
        for step, item in enumerate(pattern):
            state = item.rsplit('=', 1)[-1]
            ax.scatter(step, row_index, s=250 * (0.3 + row.support),
                       color='#D95F59' if state == 'high' else '#4C9BD6', zorder=3)
            ax.text(step, row_index, item, ha='center', va='center', fontsize=7)
        ax.plot(range(len(pattern)), [row_index] * len(pattern), color='0.55', lw=1.5)
    ax.set(yticks=range(len(data)), yticklabels=[f'{r.outcome}: sup={r.support:.2f}, SHAP={r.mean_absolute_shap:.3g}'
        for r in data.itertuples()], xlabel='Ordered event in pattern (gaps allowed)', ylabel='Pattern',
        title='Confirmed sequential patterns ranked by support and SHAP relevance')
    _save(fig, output)


def figure6_pattern_network(patterns, output, top_n=30):
    data = patterns[~patterns.contradiction].nlargest(top_n, 'combined_score')
    edges, node_frequency, node_shap = Counter(), Counter(), Counter()
    for row in data.itertuples():
        pattern = ast.literal_eval(row.pattern) if isinstance(row.pattern, str) else tuple(row.pattern)
        target = f'H{getattr(row, "horizon", 3)}={row.outcome}'
        for item in pattern:
            node_frequency[item] += row.support
            node_shap[item] += row.support * row.mean_absolute_shap
        for source, target_item in zip(pattern[:-1], pattern[1:]):
            edges[(source, target_item)] += row.support
        if pattern:
            edges[(pattern[-1], target)] += row.support
        node_frequency[target] += row.support
    nodes = sorted(set(node_frequency) |
                   {node for edge in edges for node in edge})
    angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
    position = {node: np.array([np.cos(angle), np.sin(angle)])
                for node, angle in zip(nodes, angles)}
    fig, ax = plt.subplots(figsize=(12, 9))
    colors = ['#D95F59' if '=high' in node else '#4C9BD6' if '=low' in node else '#7A6F9B'
              for node in nodes]
    # Scale within the plotted graph: summed supports can greatly exceed one.
    # Fixed caps keep nodes inside the axes and preserve readable arrow heads.
    maximum_node = max(node_frequency.values(), default=1) or 1
    maximum_edge = max(edges.values(), default=1) or 1
    sizes = np.array([350 + 1450 * node_frequency[node] / maximum_node for node in nodes])
    for (source, target), weight in edges.items():
        start, end = position[source], position[target]
        arrow = FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=12,
            linewidth=.7 + 3.0 * weight / maximum_edge, color='0.4', alpha=.45,
            connectionstyle='arc3,rad=0.08',
            shrinkA=np.sqrt(sizes[nodes.index(source)]) / 2 + 2,
            shrinkB=np.sqrt(sizes[nodes.index(target)]) / 2 + 2)
        ax.add_patch(arrow)
    coordinates = np.stack([position[node] for node in nodes]) if nodes else np.empty((0, 2))
    if len(nodes):
        ax.scatter(coordinates[:, 0], coordinates[:, 1], s=sizes, c=colors,
                   edgecolors='white', linewidths=1.2, zorder=3)
        for node, (x, y) in position.items():
            ax.text(x, y, node, ha='center', va='center', fontsize=8, zorder=4,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8,
                          'pad': 1.5})
    ax.set_title('Sequential transitions; edge thickness is summed pattern support')
    ax.set_aspect('equal')
    ax.set_xlim(-1.30, 1.30)
    ax.set_ylim(-1.30, 1.30)
    ax.axis('off')
    _save(fig, output)


def figure_global_station_rmse(station_summary, output):
    """Test RMSE of the validation-selected pooled model at each station."""
    data = station_summary[
        station_summary.partition.eq('test') &
        station_summary.horizon.eq('ALL')].copy()
    data['station'] = data.dataset.str.replace('SAGRA_', '', regex=False)
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    sns.barplot(data=data, x='station', y='root_mean_squared_error_mean',
                hue='dataset_params_test_year', palette='viridis', ax=ax)
    ax.set(xlabel='Station', ylabel='RMSE',
           title='Pooled global model error by station and rolling test year')
    ax.tick_params(axis='x', rotation=25)
    ax.legend(title='Test year', ncol=2)
    _save(fig, output)


def figure_regularization_sensitivity(summary, output):
    """Forecast error and retained inputs across TSL coefficients."""
    data = summary.copy()
    data['method'] = data.model_name
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    sns.lineplot(data=data, x='selection_params_regularization', y='mean_rmse',
                 hue='method', marker='o', ax=axes[0])
    sns.lineplot(data=data, x='selection_params_regularization', y='mean_selected',
                 hue='method', marker='o', legend=False, ax=axes[1])
    for axis in axes:
        axis.set_xscale('log')
        axis.set_xlabel('TSL regularization coefficient')
    axes[0].set_ylabel('Mean test RMSE')
    axes[1].set_ylabel('Mean retained variable-lag inputs')
    _save(fig, output)
