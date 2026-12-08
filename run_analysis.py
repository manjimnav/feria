"""Generate final SAGRA analysis and explainability artifacts for the notebook."""
import argparse
from pathlib import Path
from time import monotonic


ROOT = Path('results/SAGRA/rolling_v1')
SEEDS = (123, 456, 789, 1011, 2025)


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('El valor debe ser mayor que cero.')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root', type=Path, default=ROOT)
    parser.add_argument('--bootstrap-repetitions', type=positive_integer, default=5000)
    parser.add_argument('--seed', action='append', type=int,
                        help='Semillas para seleccionar los modelos; se puede repetir.')
    parser.add_argument('--no-global', action='store_true',
                        help='Omitir SHAP global; las tablas globales disponibles se conservan.')
    parser.add_argument('--skip-explainability', action='store_true',
                        help='Generar solo análisis estadístico y archivos del artículo.')
    parser.add_argument('--force', action='store_true',
                        help='Recalcular explicabilidad aunque haya resultados guardados.')
    args = parser.parse_args(argv)
    root = args.result_root.resolve()
    if not (root / 'results.csv').is_file():
        parser.error(f'Faltan los experimentos guardados: {root / "results.csv"}')
    if not args.skip_explainability and not (root / 'seed_runs' / 'results.csv').is_file():
        parser.error('Falta seed_runs/results.csv. Ejecuta run_repeated_seeds.py '
                     'antes de la explicabilidad o usa --skip-explainability.')

    from analyze_reviewer_results import main as build_analysis
    from src.reporting import export_paper_artifacts

    steps = [('Análisis estadístico, tablas y figuras',
              lambda: build_analysis(root, bootstrap_repetitions=args.bootstrap_repetitions))]
    if not args.skip_explainability:
        from src.explainability_batch import run_explainability_batch

        steps.append(('SHAP local/global y patrones secuenciales',
            lambda: run_explainability_batch(root, seeds=tuple(args.seed or SEEDS),
                horizons=(1, 2, 3), force=args.force, include_global=not args.no_global)))
    steps.append(('Máscaras TSL, configuraciones y manifiesto de archivos',
                  lambda: export_paper_artifacts(root)))

    for index, (description, run) in enumerate(steps, start=1):
        print(f'[{index}/{len(steps)}] {description}', flush=True)
        started = monotonic()
        run()
        print(f'    Completado en {monotonic() - started:.1f} s', flush=True)
    print(f'Resultados finales: {root}\n'
          'Abre analysis_sagra.ipynb para consultar las tablas y figuras.', flush=True)


if __name__ == '__main__':
    main()
