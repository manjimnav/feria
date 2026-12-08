# A New Rule-based Interpretable Approach for Feature Explanations

**M. J. Jiménez-Navarro**<sup>1</sup>, **A. Troncoso-García**<sup>2</sup>, **I. Sousa-Brito**<sup>3,4</sup>, **A. Troncoso**<sup>2</sup>, **F. Martínez-Álvarez**<sup>2</sup>, **M. Martínez-Ballesteros**<sup>1,5</sup>

1. Department of Computer Languages and Systems, University of Seville, ES-41012 Seville, Spain. Emails: mjimenez3@us.es, mariamartinez@us.es.
2. Data Science and Big Data Lab, Pablo de Olavide University, ES-41013 Seville, Spain. Emails: artrogar@upo.es, atrolor@upo.es, fmaralv@upo.es.
3. Escola Superior de Tecnologia e Gestão, Instituto Politécnico de Beja, 7800-295, Beja, Portugal.
4. Centre of Technology and Systems, Associated Lab of Intelligent Systems, 2829-516, Caparica, Portugal. Email: isabel.sofia@ipbeja.pt.
5. SCORE Lab, I3US Institute, University of Seville, ES-41012 Seville, Spain.

## Abstract

This study presents a novel methodology based on eXplainable Artificial Intelligence to improve deep learning models' interpretability and forecasting accuracy by focusing on the most influential features driving their predictions. The proposed approach integrates the Temporal Selection Layer within neural networks to learn a shared binary selection of variable–lag inputs during training, supporting forecasting and subsequent explanations. Attribution-based explainability methods are applied to assess feature importance, revealing the contribution of each input to the model’s predictions. To further interpret model behavior, association rules are discovered on validation data for the global predictor and checked at all stations on test data. Antecedents exclude historical evapotranspiration, and confirmation requires additional agreement beyond simpler conditions and persistence.

The proposed methodology has been applied to the reference evapotranspiration forecasting problem, a critical variable for irrigation planning and agricultural water management, particularly in arid regions, using data collected from eight meteorological stations within the *Sistema Agrometeorológico para a Gestão da Rega no Alentejo* in Portugal, covering the period from 2012 to 2022. In the station-specific comparison, incorporating the Temporal Selection Layer reduces the number of candidate inputs to 17.1–33.7% of their original size. It also decreases the mean RMSE for the feed-forward and transformer architectures, while the increases observed for LSTM and TCN remain below 1%. Furthermore, the results demonstrate that the proposed methodology provides a complementary tool to interpret the model's behavior across low and high evapotranspiration forecasts to support more informed decision-making in agricultural water management.

## Repository and data

This repository contains the FERIA experiment code for daily reference evapotranspiration (ET0) forecasting. Run all commands from the repository root.

- `src/`: forecasting, preprocessing, temporal selection, statistical analysis, SHAP and meteorological rule extraction.
- `configuration/SAGRA/`: data, model and selection search configurations.
- `data/processed_sagra_v1/`: dated inputs for the eight stations and their preprocessing report.
- `experiment.py` and `run_*.py`: experiment and analysis entry points.
- `launcher*.sh`, `slurm_environment.sh` and `slurm_run.py`: Slurm execution and environment checks.
- `tests/`: independent experiment checks.

The station files cover 2012–2022. The active protocol is `sagra_rolling_v1`, with five training years, the following validation year and the next test year:

| Training | Validation | Test |
| --- | --- | --- |
| 2013–2017 | 2018 | 2019 |
| 2014–2018 | 2019 | 2020 |
| 2015–2019 | 2020 | 2021 |
| 2016–2020 | 2021 | 2022 (available August endpoint) |

Models jointly predict one, two and three days ahead (H1–H3). Hyperparameters are selected by validation RMSE separately for each model, selection variant and fold. Local models are fitted independently at each station; a global model shares its parameters across all eight stations.

The supplied dated CSVs can be used directly. If reconstructing them from separately obtained original station records, run:

```bash
python -m src.preprocessing --source /path/to/raw/station/files
```

Outlier thresholds and scaling are fitted within each training fold. Do not mix the versioned inputs or outputs with historical experiment directories.

## Installation

Use Python 3.10 and the pinned dependencies in `requirements.txt`, which specify TensorFlow 2.10.0:

```bash
python3.10 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p logs
```

GPU execution requires a compatible TensorFlow/CUDA environment. The supplied Slurm setup currently loads `TensorFlow/2.11.0-foss-2022a-CUDA-11.8.0`; its module and virtual environment must be adapted together for the target cluster. The pinned TensorFlow environment and this cluster module are distinct software configurations.

## Reproduce training and repetitions

Execute these stages in order. Each later stage reads artifacts produced by earlier stages:

```bash
# Local hyperparameter searches: 25 proposals per station/model/variant/fold.
python experiment.py --iterations 25

# Refit selected local neural configurations with the predefined repetitions.
python run_repeated_seeds.py

# Refit selected classical configurations, including ExtraTrees.
python run_classical_repetitions.py

# Global hyperparameter searches and repeated final fits.
python run_global.py --iterations 25
```

For a restricted experiment, use a configured model name, for example:

```bash
python experiment.py --model transformer --iterations 25
python run_global.py --model lstm --iterations 25
```

Models with TSL are denoted TFF, TLSTM, TTCN and TTransformer in the analysis. Their backbone names in command-line options are `dense`, `lstm`, `tcn` and `transformer`. The active selection configuration includes `NoSelection` and `TimeSelectionLayer`; the historical constant-penalty variant is excluded.

To reproduce regularization sensitivity and resource measurements after fitting the reference configurations:

```bash
python run_regularization_sensitivity.py
python run_resource_benchmark.py
```

Results are written under `results/SAGRA/rolling_v1/`. Saved metadata identify configurations, folds, preprocessing and fitted runs. Repeated neural fits save the weights required by the explanation stage. Existing completed runs are reused where supported by each runner.

## Forecast analysis and explainability

Rebuild statistical summaries and figures from saved predictions:

```bash
python run_analysis.py --skip-explainability
```

Compute SHAP explanations and the initial sequential-pattern analysis from the saved reference fits:

```bash
python run_explainability.py --result-root results/SAGRA/rolling_v1
```

The defaults explain **local TTransformer at every station** and **global TLSTM**, both with TSL. Training data determine SHAP rankings and discretization thresholds. Use `--no-global` to restrict the run to local models or `--force` to recompute explanation artifacts. No predictor is retrained at this stage.

The informative meteorological rules discussed in the article are generated by the separate commands below. They exclude historical ET0 from antecedents and require gains over simpler conditions and persistence.

### Local rules

Freeze validation-selected rules independently for each station, then confirm that fixed list on test data:

```bash
python run_local_rules.py --validation-only
python run_local_rules.py \
  --frozen-validation results/SAGRA/rolling_v1/explainability/local_rules_validation
```

Outputs are stored in `explainability/local_rules_validation/` and `explainability/local_rules/` below the result root. Each rule describes its own station's TTransformer. Rules are computed for H1–H3; the article focuses on H3.

### Global rules

Discover shared rules using validation observations and confirm the frozen list across all eight stations:

```bash
python run_network_rules.py --validation-only \
  --output results/SAGRA/rolling_v1/explainability/network_rules_validation
python run_network_rules.py \
  --frozen-validation results/SAGRA/rolling_v1/explainability/network_rules_validation
```

Confirmed global rules are stored in `explainability/network_rules/`. Both rule analyses reuse saved forecasts and training SHAP values and can run on CPU. Confidence measures agreement with the model's predicted low/high class; agreement with observed future ET0 is reported separately.

## Slurm

Create `logs/` before submission. The launchers request eight CPUs and 24 GB of memory; the experiment, analysis and explanation jobs also request one GPU. They share thread limits and the environment initialization in `slurm_environment.sh`.

After the required training stages have completed, submit the relevant job:

```bash
sbatch launcher_classical_repetitions.sh
sbatch launcher_explainability.sh --result-root results/SAGRA/rolling_v1
sbatch launcher_analysis.sh --skip-explainability
```

Submit dependent jobs only after their inputs are complete. The current `launcher.sh` is a continuation launcher: it invokes `run_reviewer_suite.py` with `--skip-local --skip-seeds --skip-explainability`. It therefore requires the local searches and neural repetitions to have been run first; it is not a fresh-clone full-training command.

Environment overrides include `SAGRA_PROJECT_DIR`, `SAGRA_VENV` and `TENSORFLOW_MODULE`; the analysis and explanation launchers also accept `ANALYSIS_VENV`. GPU launchers check device initialization before running the requested script. The classical-repetition launcher uses CPU execution.

## Outputs and checks

The main output directories under `results/SAGRA/rolling_v1/` are:

| Path | Contents |
| --- | --- |
| `results.csv`, `runs/` | Local tuning results, metadata and dated predictions |
| `seed_runs/` | Repeated local neural fits and saved weights |
| `classical_seed_runs/` | Repeated local classical fits |
| `global/` | Global tuning results, final fits and saved weights |
| `analysis/` | Forecast summaries and statistical comparisons |
| `explainability/` | SHAP values, selected models and rule analyses |

The analysis also exports selected configurations, selection masks and `paper_artifact_manifest.csv`. Despite its historical name, this manifest is an experiment output and does not require the manuscript folder.

The `.gitignore` retains runtime code, dependency specifications, configurations, dated station inputs and independent checks. Generated results, logs, local environments, notebooks, manuscript files and internal notes are excluded from the experiment distribution.
