"""Build revised SAGRA tables, diagnostics and publication figures."""
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.analysis import best_per_fold, exclude_constant_selection, load_results
from src.figures import (figure2_rmse,
                         figure_global_station_rmse,
                         figure_regularization_sensitivity)
from src.reporting import horizon_metrics, seed_summary
from src.selection_analysis import (regularization_summary, selection_long_table,
                                    stability_tables)
from src.statistics import (dependence_diagnostics, diebold_mariano_hac,
                            pair_predictions, synchronized_block_bootstrap)


ROOT = Path('results/SAGRA/rolling_v1')


def prediction(root, code):
    return pd.read_csv(root / 'runs' / code / 'test_predictions.csv')


def _round_for_paper(frame):
    result = frame.copy()
    numeric = result.select_dtypes(include=[np.number]).columns
    result[numeric] = result[numeric].round(3)
    return result


def main(root=ROOT, bootstrap_repetitions=5000):
    """Genera tablas y figuras a partir de los resultados SAGRA ya guardados.

    ``root`` contiene los CSV y las predicciones de los experimentos.
    ``bootstrap_repetitions`` controla los remuestreos de cada comparación
    global y por estación. Los archivos se escriben en ``root / 'analysis'``.
    La barra cuenta métodos comparados con persistencia y muestra la tarea actual.
    """
    # 1. Cargar y validar resultados; elegir por RMSE de validación en cada fold.
    root = Path(root)
    results = load_results(root / 'results.csv')
    best = best_per_fold(results)
    analysis = root / 'analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    best.to_csv(analysis / 'best_per_fold.csv', index=False)

    # 2. Calcular errores por horizonte y resumir el rendimiento local.
    horizons = horizon_metrics(best, root / 'runs')
    horizons.to_csv(analysis / 'horizon_metrics.csv', index=False)
    local_paper = best.groupby(['dataset', 'model_name', 'selection_name'],
        dropna=False).agg(mae=('mean_absolute_error', 'mean'),
        rmse=('root_mean_squared_error', 'mean'), r2=('r2', 'mean'),
        folds=('dataset_params_test_year', 'nunique')).reset_index()
    _round_for_paper(local_paper).to_csv(
        analysis / 'paper_local_performance.csv', index=False)
    horizon_paper = horizons.groupby(['dataset', 'model', 'selection', 'horizon']).agg(
        mae=('mae', 'mean'), rmse=('rmse', 'mean'), folds=('test_year', 'nunique')).reset_index()
    _round_for_paper(horizon_paper).to_csv(
        analysis / 'paper_horizon_performance.csv', index=False)

    # 3. Exportar costes computacionales y dibujar la comparación de RMSE.
    resource_columns = ['dataset', 'dataset_params_test_year', 'model_name', 'selection_name',
        'training_time_seconds', 'test_inference_ms_per_origin', 'peak_python_memory_bytes',
        'input_dimension', 'model_parameters', 'n_selected_features']
    computational = best[[column for column in resource_columns if column in best]]
    computational.to_csv(analysis / 'computational_impact.csv', index=False)
    _round_for_paper(computational).to_csv(
        analysis / 'paper_computational_impact.csv', index=False)
    figure2_rmse(results, analysis / 'figure2_rmse_extreme.png',
                 analysis / 'figure2_rmse_common.png')
    (analysis / 'figure2_rmse.png').unlink(missing_ok=True)

    # 4. Emparejar cada método con persistencia y calcular diagnósticos y bootstrap.
    comparisons, dependence, correlations, dm_rows = [], [], [], []
    baselines = best[best.model_name.eq('persistence')]
    methods = best[~best.model_name.eq('persistence')].groupby(
        ['model_name', 'selection_name'])
    with tqdm(methods, total=methods.ngroups, desc='Comparaciones con persistencia',
              unit='método', dynamic_ncols=True) as progress:
        for (model_name, selection_name), method in progress:
            label = f'{model_name}__{selection_name}'
            progress.set_postfix_str(f'{label}: emparejar predicciones')
            paired_parts = []
            for row in method.itertuples():
                match = baselines[(baselines.dataset.eq(row.dataset)) &
                                  (baselines.dataset_params_test_year.eq(row.dataset_params_test_year))]
                if not match.empty:
                    paired_parts.append(pair_predictions(prediction(root, row.code),
                                                          prediction(root, match.iloc[0].code)))
            if not paired_parts:
                continue
            paired = pd.concat(paired_parts, ignore_index=True)
            progress.set_postfix_str(f'{label}: diagnósticos de dependencia y DM')
            temporal, spatial = dependence_diagnostics(paired)
            temporal['comparison'] = label
            dependence.append(temporal)
            spatial = spatial.rename_axis(index='station_a', columns='station_b')
            spatial = spatial.stack().rename('correlation').reset_index()
            spatial['comparison'] = label
            correlations.append(spatial)
            dm = diebold_mariano_hac(paired)
            dm['comparison'] = label
            dm_rows.append(dm)
            progress.set_postfix_str(f'{label}: bootstrap global')
            comparisons.append({'dataset': 'ALL_SYNCHRONIZED', 'test_year': 'ALL',
                'comparison': label, **synchronized_block_bootstrap(
                    paired, 30, bootstrap_repetitions, 123)})
            for station, station_data in paired.groupby('dataset'):
                progress.set_postfix_str(f'{label}: bootstrap {station}')
                comparisons.append({'dataset': station, 'test_year': 'ALL',
                    'comparison': label,
                    **synchronized_block_bootstrap(
                        station_data, 30, bootstrap_repetitions, 123)})

    # 5. Guardar comparaciones estadísticas y diagnósticos de dependencia.
    comparison_columns = ['dataset', 'test_year', 'comparison',
        'mean_loss_difference', 'ci_lower', 'ci_upper',
        'probability_a_better', 'relative_improvement_percent',
        'paired_standardized_effect', 'block_length', 'bootstrap_repetitions']
    comparison_frame = pd.DataFrame(comparisons, columns=comparison_columns)
    comparison_frame.to_csv(analysis / 'block_bootstrap_effects.csv', index=False)
    _round_for_paper(comparison_frame).to_csv(
        analysis / 'paper_statistical_comparisons.csv', index=False)
    if dependence:
        pd.concat(dependence).to_csv(analysis / 'loss_difference_autocorrelation.csv', index=False)
        pd.concat(correlations).to_csv(analysis / 'cross_station_loss_correlation.csv', index=False)
        pd.concat(dm_rows).to_csv(analysis / 'diebold_mariano_holm.csv', index=False)

    # 6. Si hay ejecuciones con distintas semillas, resumir variabilidad y selección TSL.
    seed_file = root / 'seed_runs' / 'results.csv'
    if seed_file.exists():
        seeds = load_results(seed_file)
        seed_table = seed_summary(seeds)
        seed_table.to_csv(analysis / 'seed_mean_sd_ci.csv', index=False)
        _round_for_paper(seed_table).to_csv(
            analysis / 'paper_seed_mean_sd_ci.csv', index=False)
        tsl_seeds = seeds[seeds.selection_name.eq('TimeSelectionLayer')]
        selected = selection_long_table(tsl_seeds)
        selected.to_csv(analysis / 'feature_selection_by_horizon.csv', index=False)
        frequency, stability = stability_tables(tsl_seeds)
        frequency.to_csv(analysis / 'selection_frequency.csv', index=False)
        stability.to_csv(analysis / 'selection_stability.csv', index=False)
        _round_for_paper(frequency).to_csv(
            analysis / 'paper_selection_frequency.csv', index=False)
        _round_for_paper(stability).to_csv(
            analysis / 'paper_selection_stability.csv', index=False)
        #figure3_selection_frequency(selected, analysis / 'figure3_selection_stability.png')

    # 7. Si hay un barrido de regularización, resumir precisión y variables retenidas.
    sensitivity_file = root / 'regularization_sensitivity' / 'results.csv'
    if sensitivity_file.exists():
        sensitivity = exclude_constant_selection(pd.read_csv(sensitivity_file))
        regularization = regularization_summary(sensitivity)
        regularization.to_csv(analysis / 'regularization_sensitivity.csv', index=False)
        _round_for_paper(regularization).to_csv(
            analysis / 'paper_regularization_sensitivity.csv', index=False)
        figure_regularization_sensitivity(
            regularization, analysis / 'figure_regularization_sensitivity.png')

    # 8. Si hay resultados globales, elegir por validación y resumir por año y estación.
    global_file = root / 'global' / 'results.csv'
    station_file = root / 'global' / 'station_metrics.csv'
    if global_file.exists() and station_file.exists():
        global_results = exclude_constant_selection(pd.read_csv(global_file))
        station_results = exclude_constant_selection(pd.read_csv(station_file))
        if global_results.empty:
            return
        method_keys = ['model_name', 'selection_name']
        selection_scores = global_results.groupby(
            method_keys, as_index=False).root_mean_squared_error_valid.mean()
        global_winners = selection_scores.loc[[
            selection_scores.root_mean_squared_error_valid.idxmin()]]
        selected_global = global_results.merge(global_winners[
            method_keys], on=method_keys)
        global_summary = selected_global.groupby(
            ['dataset_params_test_year', 'model_name', 'selection_name']).agg(
            mean_absolute_error_mean=('mean_absolute_error', 'mean'),
            mean_absolute_error_sd=('mean_absolute_error', 'std'),
            root_mean_squared_error_mean=('root_mean_squared_error', 'mean'),
            root_mean_squared_error_sd=('root_mean_squared_error', 'std'),
            r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'),
            station_macro_rmse_mean=('station_macro_rmse', 'mean'),
            seeds=('seed', 'nunique')).reset_index()
        global_summary.to_csv(analysis / 'global_performance.csv', index=False)
        _round_for_paper(global_summary).to_csv(
            analysis / 'paper_global_performance.csv', index=False)
        selected_station = station_results.merge(global_winners[
            method_keys], on=method_keys)
        station_summary = selected_station.groupby(
            ['dataset', 'dataset_params_test_year', 'partition', 'horizon']).agg(
            mean_absolute_error_mean=('mean_absolute_error', 'mean'),
            mean_absolute_error_sd=('mean_absolute_error', 'std'),
            root_mean_squared_error_mean=('root_mean_squared_error', 'mean'),
            root_mean_squared_error_sd=('root_mean_squared_error', 'std'),
            r2_mean=('r2', 'mean'), r2_sd=('r2', 'std'),
            seeds=('seed', 'nunique')).reset_index()
        station_summary.to_csv(analysis / 'global_station_performance.csv', index=False)
        _round_for_paper(station_summary).to_csv(
            analysis / 'paper_global_station_performance.csv', index=False)
        figure_global_station_rmse(
            station_summary, analysis / 'figure_global_station_rmse.png')


if __name__ == '__main__':
    main()
