from tensorflow import keras
from tensorflow.keras import layers
from functools import partial
from .layer import TimeSelectionLayer, binary_sigmoid_unit, TimeSelectionLayerConstant
import numpy as np
from sklearn.base import BaseEstimator
import yaml
import importlib
import inspect
import os

def get_hyperparameters() -> tuple:
    """
    Get hyperparameters for the model.

    Returns:
        tuple: A tuple containing loss and metrics.
    """

    loss = keras.losses.MSE
    metrics = [keras.metrics.MSE, keras.metrics.MAE,
               keras.metrics.mean_absolute_percentage_error]

    return loss, metrics


def get_base_layer(layer_type: str) -> callable:
    """
    Get the base layer function based on the layer type.

    Args:
        layer_type (str): The type of layer ('dense', 'lstm', or 'cnn').

    Returns:
        callable: The base layer function.
    """
    if layer_type == 'dense':
        layer_base = layers.Dense
    elif layer_type == 'lstm':
        layer_base = layers.LSTM
    elif layer_type == 'cnn':
        layer_base = partial(layers.Conv1D, kernel_size=3)

    return layer_base

def head_layers(parameters: dict, n_features_out: int, name: str = '') -> list:
    """
    Create head layers based on the selection type in the parameters.

    Args:
        parameters (dict): The model parameters.
        n_features_out (int): Number of output features.
        name (str, optional): Name for the layers. Defaults to ''.

    Returns:
        list: List of head layers.
    """
    selection = parameters['selection']['name']
    select_timesteps = parameters['dataset']['params'].get('select_timesteps', True)
    
    head_layers = []
    if selection == 'TimeSelectionLayer':
        regularization = parameters['selection']['params']['regularization']
        head_layers.append(TimeSelectionLayer(num_outputs=n_features_out,
                           regularization=regularization, name=f'{name}'))

    elif selection == 'TimeSelectionLayerConstant':
        regularization = parameters['selection']['params']['regularization']
        head_layers.append(TimeSelectionLayerConstant(num_outputs=n_features_out,
                           regularization=regularization, name=f'{name}'))
    
    if parameters['model']['name'] == 'dense':
        head_layers.append(layers.Flatten())
    
    if len(head_layers)>0:
        return head_layers
    else:
        return None
    

def get_tf_model(parameters: dict, label_idxs: list, values_idxs: list,
                 input_size=None) -> keras.Model:
    """
    Create a TensorFlow model based on the given parameters.

    Args:
        parameters (dict): The model parameters.
        label_idxs (list): List of label indices.
        values_idxs (list): List of value indices.

    Returns:
        keras.Model: The TensorFlow model.
    """
    model = parameters['model']['name']
    n_layers = parameters['model']['params']['layers']
    n_units = parameters['model']['params']['units']
    dropout = parameters['model']['params']['dropout']
    lr = parameters['model']['params']['lr']
    pred_len = parameters['dataset']['params']['pred_len']
    seq_len = parameters['dataset']['params']['seq_len']
    
    loss, metrics = get_hyperparameters()

    n_features_in = input_size or (len(label_idxs) + len(values_idxs))
    n_features_out = len(label_idxs)
        
    layer_base = get_base_layer(model)
    
    inputs_raw = layers.Input(shape=(seq_len*n_features_in,), name='inputs')
    inputs = layers.Reshape((seq_len, n_features_in), name='inputs_reshaped')(inputs_raw)
    
    header_layers = head_layers(parameters, n_features_out*pred_len, name='selection_in')
    x = keras.Sequential(header_layers)(inputs) if header_layers else inputs
    
    for i in range(n_layers):

        if model == 'lstm' and i < n_layers-1:
            kargs = {"return_sequences": True}
        else:
            kargs = {}

        x = layer_base(n_units, activation="relu" if model != 'lstm' else "tanh", name=f"layer{i}", **kargs)(x)
        x = layers.Dropout(dropout)(x)
        
    outputs = layers.Dense(n_features_out*pred_len, name="output")(x)
    model = keras.Model(inputs=inputs_raw, outputs=outputs, name="tsmodel")
        
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=metrics
    )
    
    return model


def get_sk_model(parameters: dict) -> BaseEstimator:

    with open(f'{os.path.dirname(os.path.abspath(__file__))}/skmodels.yaml', 'r') as stream:
        available_models_config = yaml.safe_load(stream)

    try:
        model_config = available_models_config[parameters['model']['name']]
        model_name, import_module, model_params = model_config['name'], model_config['module'], model_config.get('args', {})
        MODEL_CLASS = getattr(importlib.import_module(import_module), model_name)

    except Exception as e:
        print(e)
        raise NotImplementedError("Model not found or installed.")

    model_inspect = inspect.getfullargspec(MODEL_CLASS)
    if model_inspect.kwonlydefaults is not None:
        arguments = list(model_inspect.kwonlydefaults.keys())
        if 'random_state' in arguments:
            model_params.update({'random_state': parameters.get('seed', 123)})
        if 'n_jobs' in arguments:
            model_params.update({'n_jobs':-1})

    model_params.update(parameters['model']['params'])

    model_params.pop('type', None)

    model = MODEL_CLASS(**model_params)

    return model


def get_model(parameters: dict, label_idxs: list, values_idxs: list,
              input_size=None):
    """
    Create a model based on the given parameters.

    Args:
        parameters (dict): The model parameters.
        label_idxs (list): List of label indices.
        values_idxs (list): List of value indices.

    Returns:
        object: The model.
    """

    model_type = parameters['model']['params']['type']

    if parameters['model']['name'] == 'persistence':
        from .baselines import PersistenceRegressor
        if len(label_idxs) != 1 or parameters['selection']['name'] != 'NoSelection':
            raise ValueError('SAGRA persistence requires one target and NoSelection')
        n_features = len(label_idxs) + len(values_idxs)
        last_target = (parameters['dataset']['params']['seq_len'] - 1) * n_features + label_idxs[0]
        return PersistenceRegressor(last_target, parameters['dataset']['params']['pred_len'])

    if parameters['model']['name'] == 'et0_ar_ridge':
        from .baselines import DirectRidgeAutoregressor
        if parameters['selection']['name'] != 'NoSelection':
            raise ValueError('ET0 autoregression requires NoSelection')
        if parameters['model']['params'].get('input_features') != 'target_et0':
            raise ValueError('ET0 autoregression must use only target_et0 lags')
        return DirectRidgeAutoregressor(parameters['model']['params']['log10_alpha'])

    if parameters['model']['name'] == 'et0_ar_ols':
        from sklearn.linear_model import LinearRegression
        if (parameters['selection']['name'] != 'NoSelection' or
                parameters['model']['params'].get('input_features') != 'target_et0'):
            raise ValueError('OLS autoregression must use only target_et0 lags')
        return LinearRegression()

    if parameters['model']['name'] == 'weather_ridge':
        from .baselines import DirectRidgeAutoregressor
        expected = 'tmed,hrmed,rsg,vvmed'
        if parameters['selection']['name'] != 'NoSelection' or parameters['model']['params'].get('input_features') != expected:
            raise ValueError('weather_ridge requires the predeclared meteorological subset')
        return DirectRidgeAutoregressor(parameters['model']['params']['log10_alpha'])

    if parameters['model']['name'] in ('tcn', 'transformer', 'tft'):
        from .neural_models import build_modern_model
        return build_modern_model(parameters, input_size or len(label_idxs) + len(values_idxs))

    if model_type == 'tensorflow':
        model = get_tf_model(parameters, label_idxs, values_idxs, input_size)
    else:
        model = get_sk_model(parameters)

    return model


def get_selected_idxs(model: keras.Model, features: np.ndarray) -> set:
    """
    Get selected indices from the model's selection layers.

    Args:
        model (keras.Model): The TensorFlow model.
        features (np.ndarray): Input features.

    Returns:
        set: Set of selected indices.
    """
    
    selected_idxs = set()
    for layer in model.layers:
        if 'selection' in layer.name:
            mask = binary_sigmoid_unit(layer.get_mask()).numpy()
            selected_idxs = selected_idxs.union(np.arange(0, features.flatten().shape[0])[
                mask.flatten().astype(bool)].tolist())
        elif type(layer) == keras.Sequential:
            selected_idxs = selected_idxs.union(get_selected_idxs(layer, features))
    return selected_idxs


if __name__=="__main__":

    model = get_sk_model({"model": {"name": "extratrees", "params": {}}})

    print(model)
