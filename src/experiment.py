import yaml
from itertools import product
import numpy as np
import pandas as pd
from .dataset import (get_values_and_labels_index, split, scale, windowing,
                      get_feature_names, get_model_input_indexes, fold_years)
from .preprocessing import clean_fold, PROTOCOL_VERSION
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from .model import get_model, get_selected_idxs
from pathlib import Path
import tensorflow as tf
import time
from IPython.display import display, clear_output
import random
import os
import hashlib
import json
import tracemalloc
import uuid
from copy import deepcopy
from typing import Tuple, Iterable, Union, Optional
from sklearn.base import BaseEstimator

class ExperimentInstance:

    """
    Initialize an ExperimentInstance which runs a single experiment with a set of parameters.

    Args:
        parameters (dict): Experiment parameters.
    """

    def __init__(self, parameters, artifact_root=None) -> None:
        
        self.parameters = deepcopy(parameters)
        self.parameters.setdefault('seed', 123)
        self.metrics = pd.DataFrame()
        self.data = None
        self.scaler = None
        self.model = None
        self.dataset = self.parameters['dataset']['name']
        self.label_idxs, self.values_idxs = [], []
        self.code = self.dict_hash(self.parameters)
        self.selected_idxs = []
        self.raw_results_ = []
        self.data_train = None
        self.prediction_frames_ = []
        self.artifact_root = Path(artifact_root) if artifact_root else None

        parent_directory = Path(__file__).resolve().parents[1]
        self.dataset_path = str(parent_directory / 'data' / 'processed_sagra_v1' / self.dataset / 'data.csv')

    def convert(self, num):
        if isinstance(num, np.int64) or isinstance(num, np.int32): return int(num)  
        raise TypeError

    def dict_hash(self, dictionary:dict) -> str:
        """
        MD5 hash of the parameters used as experiment identifier.
        
        """
        dhash = hashlib.md5()
        # We need to sort arguments so {'a': 1, 'b': 2} is
        # the same as {'b': 2, 'a': 1}
        encoded = json.dumps(dictionary, sort_keys=True, default=self.convert).encode()
        dhash.update(encoded)
        return dhash.hexdigest()

    def preprocess_data(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Preprocess the data for training.

        Returns:
            Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]: Training, validation, and test datasets.
        """
        self.label_idxs, self.values_idxs = get_values_and_labels_index(self.data)
        if len(self.values_idxs)<1 and not self.parameters['dataset']['params'].get('select_timesteps', True):
            raise Exception(f"Cannot select features in dataset {self.parameters['dataset']['name']}")

        model_type = self.parameters['model']['params']['type']

        train_df, valid_df, test_df = split(self.data, self.parameters)

        (train_df, valid_df, test_df), self.imputed_mask, self.cleaning_report = clean_fold(
            train_df, valid_df, test_df,
            self.parameters['dataset']['params']['zscore_threshold'])
        self.partition_dates = {
            name: (str(part.index.min().date()), str(part.index.max().date()))
            for name, part in [('train', train_df), ('valid', valid_df), ('test', test_df)]
        }

        train_scaled, valid_scaled, test_scaled, self.scaler = scale(train_df, valid_df, test_df)

        # TSL learns a zero mask inside the network. All input dimensions are kept.
        if self.parameters['selection']['name'] not in ('NoSelection', 'TimeSelectionLayer', 'TimeSelectionLayerConstant'):
            raise ValueError('This SAGRA protocol supports NoSelection and embedded TSL only')
        self.model_input_idxs = get_model_input_indexes(self.data, self.parameters)
        self.selected_idxs = self.model_input_idxs.copy()

        data_train, data_valid, data_test, self.origins, self.data_train = windowing(
            train_scaled, valid_scaled, test_scaled, self.values_idxs,
            self.label_idxs, self.model_input_idxs, self.parameters)
        
        return data_train, data_valid, data_test

    def read_data(self) -> None:
        """Read data from the dataset path."""
        self.data = pd.read_csv(self.dataset_path)
        if 'date' not in self.data:
            raise ValueError('Dated SAGRA data required; run python -m src.preprocessing')
        self.data['date'] = pd.to_datetime(self.data['date'])
        self.data['year'] = self.data.date.dt.year
        self.data_sha256 = hashlib.sha256(Path(self.dataset_path).read_bytes()).hexdigest()
    
    def recursive_items(self, dictionary, parent_key=None) -> Iterable:
        """
        Recursively iterate over dictionary items.

        Args:
            dictionary (dict): The input dictionary.
            parent_key (str, optional): The parent key in the recursion. Defaults to None.

        Yields:
            Iterable: Key-value pairs.
        """
        for key, value in dictionary.items():
            key = key if parent_key is None else parent_key+'_'+key
            if type(value) is dict:
                yield from self.recursive_items(value, parent_key=key)
            else:
                yield (key, value)

    
    def train_tf(self, model: tf.keras.Model, data_train: tf.data.Dataset, data_valid: tf.data.Dataset) -> Tuple[tf.keras.Model, tf.keras.callbacks.History]:
        """
        Train a TensorFlow model.

        Args:
            model (tf.keras.Model): The model to train.
            data_train (tf.data.Dataset): Training data.
            data_valid (tf.data.Dataset): Validation data.

        Returns:
            Tuple[tf.keras.Model, tf.keras.callbacks.History]: Trained model and training history.
        """

        callback = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=int(self.parameters['model']['params'].get('patience', 10)),
            restore_best_weights=True)

        history = model.fit(
            data_train,
            epochs=self.parameters['model']['params'].get('epochs', 100),
            callbacks=[callback],
            validation_data=data_valid,
            verbose = 0
        )

        if 'TimeSelectionLayer' in self.parameters['selection']['name']:
            local = sorted(get_selected_idxs(
                model, get_feature_names(self.data, self.parameters)[self.model_input_idxs]))
            self.selected_idxs = self.model_input_idxs[local]

        return model, history
    
    def train_sk(self, model: BaseEstimator, data_train: np.ndarray) -> Tuple[BaseEstimator, None]:
        """
        Train a scikit-learn model.

        Args:
            model: The scikit-learn model to train.
            data_train (tuple): Training data as a tuple of inputs and outputs.

        Returns:
            Tuple[Any, None]: Trained model and None (no training history).
        """

        model_name = self.parameters['model']['name']

        model.fit(data_train[0], data_train[1])

        features = get_feature_names(self.data, self.parameters)
        features_idxs = self.model_input_idxs

        if model_name == 'lasso':
            importances = np.abs(model.coef_)
            if importances.ndim > 1:
                importances = importances.max(axis=0)
        elif hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            importances = np.ones(len(features_idxs))

        self.selected_idxs = features_idxs[importances>0]

        return model, None

    def train(self, model: Union[tf.keras.Model, BaseEstimator], data_train, data_valid) -> Tuple[Union[tf.keras.Model, BaseEstimator], Optional[tf.keras.callbacks.History]]:
        """
        Train a model.

        Args:
            model: The model to train.
            data_train: Training data.
            data_valid: Validation data.

        Returns:
            Tuple[Union[tf.keras.Model, Any], Optional[tf.keras.callbacks.History]]: Trained model and training history (if available).
        """

        model_type = self.parameters['model']['params']['type']

        if model_type == 'tensorflow':
            model, history = self.train_tf(model, data_train, data_valid)
        else:
            model, history = self.train_sk(model, data_train)

        return model, history
        

    def calculate_metrics(self, model, history, data_test, data_valid,
                          duration, peak_python_memory_bytes):
        """
        Calculate evaluation metrics.

        Args:
            model: The trained model.
            history: The training history (optional).
            data_test (tuple): Test data as a tuple of inputs and outputs.
            data_valid (tf.data.Dataset): Validation data.
            duration (float): Duration of training.

        Returns:
            Tuple[pd.DataFrame, tf.Tensor, tf.Tensor, tf.Tensor]: Metrics DataFrame, test data inputs, true values, and predictions.
        """

        model_type = self.parameters['model']['params']['type']
        
        mean = self.scaler.mean_[self.label_idxs]
        std = self.scaler.scale_[self.label_idxs]

        predict_args = {'verbose': 0} if model_type == 'tensorflow' else {}
        inference_start = time.perf_counter()
        predictions = model.predict(data_test[0], **predict_args)
        inference_duration = time.perf_counter() - inference_start
        predictions_valid = model.predict(data_valid[0], **predict_args)

        true = data_test[1]*std + mean
        true_valid = data_valid[1]*std + mean
        predictions = predictions*std + mean
        predictions_valid = predictions_valid*std + mean

        metrics = pd.DataFrame({'mean_squared_error': mean_squared_error(true, predictions), 
                                'root_mean_squared_error': np.sqrt(mean_squared_error(true, predictions)),
                'mean_absolute_error': mean_absolute_error(true, predictions),
                'mean_absolute_percentage_error': mean_absolute_percentage_error(true, predictions),
                'r2': r2_score(true, predictions),
                'mean_absolute_error_valid': mean_absolute_error(true_valid, predictions_valid),
                'root_mean_squared_error_valid': np.sqrt(mean_squared_error(true_valid, predictions_valid)),
                'mean_squared_error_valid': mean_squared_error(true_valid, predictions_valid),
                }, index=[0])

        metrics['dataset'] = self.dataset
        for key, value in self.recursive_items(self.parameters):
            metrics[key] = value
        
        original_features = get_feature_names(self.data, self.parameters)
        metrics['features'] = [original_features.tolist()]
        metrics['selected_features'] = [original_features[sorted(self.selected_idxs)].tolist()]
        metrics['n_original_features'] = len(original_features)
        metrics['n_selected_features'] = len(self.selected_idxs)
        metrics['percentage_retained'] = 100 * len(self.selected_idxs) / len(original_features)
        metrics['input_dimension'] = len(self.model_input_idxs)
        metrics['candidate_input_dimension'] = len(original_features)
        metrics['protocol_version'] = PROTOCOL_VERSION
        metrics['data_sha256'] = self.data_sha256
        for partition, dates in self.partition_dates.items():
            metrics[f'{partition}_start'], metrics[f'{partition}_end'] = dates
        metrics['n_test_origins'] = len(self.origins[2])

        metrics['duration'] = duration
        metrics['training_time_seconds'] = duration
        metrics['test_inference_time_seconds'] = inference_duration
        metrics['test_inference_ms_per_origin'] = 1000 * inference_duration / len(data_test[0])
        metrics['peak_python_memory_bytes'] = peak_python_memory_bytes
        if model_type == 'tensorflow':
            metrics['model_parameters'] = model.count_params()
        elif hasattr(model, 'coef_'):
            metrics['model_parameters'] = np.asarray(model.coef_).size
        elif hasattr(model, 'tree_'):
            metrics['model_parameters'] = model.tree_.node_count
        elif hasattr(model, 'estimators_'):
            metrics['model_parameters'] = sum(
                estimator.tree_.node_count for estimator in np.ravel(model.estimators_)
                if hasattr(estimator, 'tree_'))
        else:
            metrics['model_parameters'] = 0

        if history is not None:
            metrics['history'] = str(history.history.get('val_loss', None))
            metrics['val_loss'] = min(history.history.get('val_loss', None))

        metrics['code'] = self.code

        for partition, dates, observed, predicted in [
            ('valid', self.origins[1], true_valid, predictions_valid),
            ('test', self.origins[2], true, predictions),
        ]:
            pred_len = int(self.parameters['dataset']['params']['pred_len'])
            frame = pd.DataFrame({
                'dataset': self.dataset,
                'dataset_params_test_year': self.parameters['dataset']['params']['test_year'],
                'code': self.code, 'partition': partition,
                'origin': np.repeat(dates.to_numpy(), pred_len),
                'horizon': np.tile(np.arange(1, pred_len + 1), len(dates)),
                'y_true': observed.reshape(-1), 'y_pred': predicted.reshape(-1),
            })
            frame['target_date'] = frame.origin + pd.to_timedelta(frame.horizon, unit='D')
            frame['target_imputed'] = self.imputed_mask.loc[
                pd.DatetimeIndex(frame.target_date), 'target_et0'].to_numpy()
            self.prediction_frames_.append(frame)
            if self.artifact_root:
                destination = self.artifact_root / self.code
                destination.mkdir(parents=True, exist_ok=True)
                frame.to_csv(destination / f'{partition}_predictions.csv', index=False)

        if self.artifact_root:
            metadata = {'parameters': self.parameters, 'protocol_version': PROTOCOL_VERSION,
                        'data_sha256': self.data_sha256, 'cleaning': self.cleaning_report,
                        'partition_dates': self.partition_dates,
                        'features': original_features.tolist(),
                        'selected_features': original_features[sorted(self.selected_idxs)].tolist(),
                        'scaler_mean': self.scaler.mean_.tolist(),
                        'scaler_scale': self.scaler.scale_.tolist()}
            (self.artifact_root / self.code / 'metadata.json').write_text(
                json.dumps(metadata, indent=2, default=self.convert), encoding='utf-8')

        true = true.flatten()
        predictions = predictions.flatten()
        
        return metrics, data_test[0], true, predictions
    
    def execute_one(self) -> Tuple[pd.DataFrame, tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Execute a single experiment instance.

        Returns:
            Tuple[pd.DataFrame, tf.Tensor, tf.Tensor, tf.Tensor]: Metrics DataFrame, test data inputs, true values, and predictions.
        """
        data_train, data_valid, data_test = self.preprocess_data()

        model = get_model(self.parameters, self.label_idxs, self.values_idxs,
                          input_size=(len(self.model_input_idxs) //
                                      int(self.parameters['dataset']['params']['seq_len'])))

        tracemalloc.start()
        start = time.perf_counter()
        self.model, history = self.train(model, data_train, data_valid)
        duration = time.perf_counter() - start
        _, peak_python_memory_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        metrics = self.calculate_metrics(self.model, history, data_test, data_valid,
                                         duration, peak_python_memory_bytes)

        return metrics
    
    def run(self) -> pd.DataFrame:
        """
        Run the experiment instance.

        Returns:
            pd.DataFrame: Metrics DataFrame.
        """
        
        self.read_data()

        years = fold_years(self.data, self.parameters)
        self.metrics = pd.DataFrame()
        self.raw_results_ = []
        self.prediction_frames_ = []
        for test_year in years:
            self.parameters['dataset']['params']['test_year'] = test_year
            self.parameters['protocol_version'] = PROTOCOL_VERSION
            self.parameters['data_sha256'] = self.data_sha256
            self.code = self.dict_hash(self.parameters)
            # Every fold is an independent fit with the existing seed policy.
            tf.keras.backend.clear_session()
            seed = int(self.parameters['seed'])
            tf.random.set_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            metrics, inputs, true, predictions = self.execute_one()
            self.metrics = pd.concat([self.metrics, metrics], ignore_index=True)
            target_dates = self.prediction_frames_[-1]['target_date'].to_numpy()
            self.raw_results_.append((target_dates, inputs, true, predictions))
        return self.metrics


class ExperimentLauncher:

    """
    Initialize an ExperimentLauncher.

    Args:
        config_path (str): Path to the configuration files.
        save_file (str, optional): Path to save the results CSV file. Defaults to "../results/TimeSelection/results.csv".
        search_type (str, optional): Search type, either 'grid' or 'bayesian'. Defaults to 'grid'.
        iterations (int, optional): Number of iterations for Bayesian optimization. Defaults to 10.
    """

    def __init__(self, config_path, save_file="results/SAGRA/rolling_v1/results.csv", search_type='grid', iterations=10) -> None:
        
        data_config, selection_config, model_config = f"{config_path}data_config.yaml", f"{config_path}selection_config.yaml", f"{config_path}model_config.yaml"

        self.data_configuration = self.load_config(data_config)
        self.selection_configuration = self.load_config(selection_config)
        self.model_configuration = self.load_config(model_config)
        self.save_file = save_file
        self.search_type = search_type
        self.iterations = iterations
        self.optimizer = None
        self.suggested_point = None


        if os.path.exists(self.save_file):
            self.metrics = pd.read_csv(self.save_file)
        else:
            self.metrics = pd.DataFrame()
    
    def nested_product(self, configurations: Union[dict, list]) -> Iterable:
        """
        Generate nested product configurations.

        Args:
            configurations: Configuration dictionary.

        Yields:
            Iterable: Nested product configurations.
        """
        if isinstance(configurations, list):
            for value in configurations:
                yield from ([value] if not isinstance(value, (dict, list)) else self.nested_product(value))
        elif isinstance(configurations, dict):
            for key, value in configurations.items():
                if isinstance(value, list) and len(value)==3 and isinstance(value[2], dict) and 'step' in value[2]:
                    configurations[key] = list(np.arange(value[0], value[1]+value[2]['step'], value[2]['step']))
                    
            for i in product(*map(self.nested_product, configurations.values())):
                yield dict(zip(configurations.keys(), i))
        else:
            yield configurations

    def load_config(self, path: str) -> dict:
        """
        Load a YAML configuration file.

        Args:
            path (str): Path to the YAML configuration file.

        Returns:
            dict: Loaded configuration as a dictionary.
        """
        config = {}
        with open(path, "r") as stream:
            try:
                config = yaml.safe_load(stream)
            except yaml.YAMLError as exc:
                print(exc)
                raise Exception("Configuration at path {path} was not found")
        return config
    
    def seed(self, seed: int = 123) -> None:
        """
        Seed random number generators for reproducibility.

        Args:
            seed (int, optional): Random seed. Defaults to 123.
        """
        tf.random.set_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    def transform_to_bounds(self, general_params: dict) -> dict:
        """
        Transform general parameters to bounds for Bayesian optimization.

        Args:
            general_params (dict): General parameters.

        Returns:
            dict: Bounds for Bayesian optimization.
        """
        bounds = {}
        for general_key in ('dataset', 'selection', 'model'):
            if general_params[general_key]['params'] is not None:
                bound_params = {key: value for key, value in general_params[general_key]['params'].items() if type(value) == list}

                bounds.update(bound_params)
        
        return bounds
    
    def update_params(self, optimized_params: dict, general_params: dict) -> dict:
        """
        Update general parameters with optimized values.

        Args:
            optimized_params (dict): Optimized parameters.
            general_params (dict): General parameters.

        Returns:
            dict: Updated general parameters.
        """
        
        params = deepcopy(general_params)
        for general_key in ('dataset', 'selection', 'model'):
            if params[general_key]['params'] is not None:
                keys_to_update = list(params[general_key]['params'].keys())
                for key_to_update in keys_to_update:
                    
                    if key_to_update in optimized_params:
                        BuiltinClass = params[general_key]['params'][key_to_update][0].__class__
                        params[general_key]['params'][key_to_update] = BuiltinClass(optimized_params[key_to_update])
        return params
    
    def bayesian_optimization(self, general_params: dict) -> Iterable:
        """
        Perform Bayesian optimization for hyperparameter search.

        Args:
            general_params (dict): General parameters.

        Yields:
            Iterable: Hyperparameter configurations.
        """

        bounds = self.transform_to_bounds(general_params)

        if not bounds:
            self.optimizer = None
            yield deepcopy(general_params)
            return

        from bayes_opt import BayesianOptimization

        self.optimizer = BayesianOptimization(
            f=None,
            pbounds=bounds,
            verbose=0,
            random_state=1,
        )

        #utility = UtilityFunction(kind="ucb", kappa=2.576)

        for _ in range(self.iterations):
            optimized_params = self.optimizer.suggest()      
            self.suggested_point = optimized_params

            params = self.update_params(optimized_params, general_params)

            yield params

    def search_hyperparameters(self, general_params: dict) -> Iterable:
        """
        Search hyperparameters using grid search or Bayesian optimization.

        Args:
            general_params (dict): General parameters.

        Yields:
            Iterable: Hyperparameter configurations.
        """
        if general_params['model']['name'] == 'persistence':
            # Only the latest ET0 is used; lookback tuning would duplicate forecasts.
            self.optimizer = None
            self.suggested_point = None
            params = deepcopy(general_params)
            params['dataset']['params']['seq_len'] = 1
            yield params
        elif self.search_type == 'grid':
            yield from self.nested_product(general_params)
        elif self.search_type == 'bayesian':
            yield from self.bayesian_optimization(general_params)

    def register_score(self, metrics):
        """Register the numeric proposal, including when rounded parameters were cached."""
        if self.search_type == 'bayesian' and self.optimizer is not None:
            point = self.suggested_point
            numeric_point = np.array([point[key] for key in self.optimizer.space.keys])
            if numeric_point not in self.optimizer.space:
                self.optimizer.register(
                    params=point,
                    target=-float(metrics['root_mean_squared_error_valid'].mean()),
                )

    def save_metrics(self):
        """Merge by run code and retry Windows atomic replacement safely."""
        destination = Path(self.save_file)
        lock = destination.with_suffix(destination.suffix + '.lock')
        descriptor = None
        for attempt in range(240):
            try:
                descriptor = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if attempt == 239:
                    raise TimeoutError(f'Timed out waiting for results lock: {lock}')
                time.sleep(.25)
        try:
            os.write(descriptor, str(os.getpid()).encode())
            if destination.exists():
                disk = pd.read_csv(destination)
                self.metrics = pd.concat([disk, self.metrics], ignore_index=True)
                self.metrics = self.metrics.drop_duplicates('code', keep='last')
            temporary = destination.with_name(
                f'{destination.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
            self.metrics.to_csv(temporary, index=False)
            for attempt in range(20):
                try:
                    temporary.replace(destination)
                    return
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(.25)
        finally:
            if descriptor is not None:
                os.close(descriptor)
            lock.unlink(missing_ok=True)
        

    def run(self) -> pd.DataFrame:
        """
        Run the experiment launcher.

        Returns:
            pd.DataFrame: Metrics DataFrame.
        """

        Path(self.save_file).parent.mkdir(parents=True, exist_ok=True)
        for dataset, selection, model in product(self.data_configuration, self.selection_configuration, self.model_configuration):
            model_definition = deepcopy(self.model_configuration[model])
            allowed_selections = model_definition.pop('selection_modes', None)
            if allowed_selections is not None and selection not in allowed_selections:
                continue
            if model_definition['type'] == 'sklearn' and selection != 'NoSelection':
                continue
            general_params = {
                'dataset': {'name': dataset, 'params': deepcopy(self.data_configuration[dataset])},
                'selection': {'name': selection, 'params': deepcopy(self.selection_configuration[selection])},
                'model': {'name': model, 'params': model_definition},
                'protocol_version': PROTOCOL_VERSION,
            }
            # Determine folds before search: future validation years never inform an earlier test.
            probe = ExperimentInstance(general_params)
            probe.read_data()
            general_params['data_sha256'] = probe.data_sha256
            for test_year in fold_years(probe.data, general_params):
                fold_params = deepcopy(general_params)
                fold_params['dataset']['params']['test_year'] = test_year
                for params in self.search_hyperparameters(fold_params):
                    self.seed()
                    experiment = ExperimentInstance(params, artifact_root=Path(self.save_file).parent / 'runs')
                    cached = self.metrics.loc[self.metrics.get('code', pd.Series(index=self.metrics.index, dtype=str)) == experiment.code]
                    if not cached.empty:
                        self.register_score(cached)
                        continue
                    metrics = experiment.run()
                    self.register_score(metrics)
                    self.metrics = pd.concat([self.metrics, metrics], ignore_index=True)
                    self.save_metrics()
                    #clear_output(wait=True)
                    #display(self.metrics.tail())
        return self.metrics
