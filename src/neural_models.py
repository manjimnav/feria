"""TensorFlow multi-horizon architectures used by the revised SAGRA study."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .layer import TimeSelectionLayer, TimeSelectionLayerConstant


def _selected_inputs(inputs, parameters, seq_len, n_features):
    x = layers.Reshape((seq_len, n_features), name='inputs_reshaped')(inputs)
    selection = parameters['selection']['name']
    if selection in ('TimeSelectionLayer', 'TimeSelectionLayerConstant'):
        cls = TimeSelectionLayer if selection == 'TimeSelectionLayer' else TimeSelectionLayerConstant
        # Match Dense/LSTM: num_outputs controls only the penalty scaling; the
        # learned mask shape is inferred from the full (time, variable) input.
        x = cls(parameters['dataset']['params']['pred_len'],
                regularization=parameters['selection']['params']['regularization'],
                name='selection_in')(x)
    return x


def _compile(inputs, x, parameters, name):
    output = layers.Dense(parameters['dataset']['params']['pred_len'], name='output')(x)
    model = keras.Model(inputs, output, name=name)
    model.compile(keras.optimizers.Adam(parameters['model']['params']['lr']),
                  loss='mse', metrics=['mse', 'mae', 'mape'])
    return model


def build_tcn(parameters, n_features):
    p, d = parameters['model']['params'], parameters['dataset']['params']
    inputs = layers.Input((d['seq_len'] * n_features,), name='inputs')
    x = _selected_inputs(inputs, parameters, d['seq_len'], n_features)
    channels, blocks = int(p['units']), int(p['layers'])
    x = layers.Dense(channels, name='input_projection')(x)
    for block in range(blocks):
        residual = x
        dilation = 2 ** block
        for conv in range(2):
            x = layers.Conv1D(channels, int(p['kernel_size']), padding='causal',
                              dilation_rate=dilation, activation='relu',
                              name=f'tcn_b{block}_c{conv}')(x)
            x = layers.Dropout(float(p['dropout']))(x)
        x = layers.LayerNormalization()(layers.Add()([residual, x]))
    x = layers.Lambda(lambda value: value[:, -1], name='last_context')(x)
    return _compile(inputs, x, parameters, 'tcn')


class PositionalEncoding(layers.Layer):
    def call(self, inputs):
        length, width = tf.shape(inputs)[1], tf.shape(inputs)[2]
        position = tf.cast(tf.range(length)[:, None], tf.float32)
        dimension = tf.cast(tf.range(width)[None, :], tf.float32)
        rates = tf.pow(10000.0, -(2.0 * tf.floor(dimension / 2.0)) /
                       tf.cast(width, tf.float32))
        angles = position * rates
        parity = tf.cast(tf.math.floormod(tf.range(width), 2)[None, :], tf.bool)
        encoding = tf.where(parity, tf.cos(angles), tf.sin(angles))
        return inputs + encoding[None, :, :]


def _transformer_block(x, width, heads, ff_dim, dropout, prefix, causal=False):
    attention = layers.MultiHeadAttention(num_heads=heads,
        key_dim=max(1, width // heads), dropout=dropout, name=f'{prefix}_attention')
    attended = attention(x, x, use_causal_mask=causal)
    x = layers.LayerNormalization(name=f'{prefix}_attention_norm')(
        x + layers.Dropout(dropout)(attended))
    feed = layers.Dense(ff_dim, activation='relu', name=f'{prefix}_ff1')(x)
    feed = layers.Dense(width, name=f'{prefix}_ff2')(layers.Dropout(dropout)(feed))
    return layers.LayerNormalization(name=f'{prefix}_ff_norm')(
        x + layers.Dropout(dropout)(feed))


def build_transformer(parameters, n_features):
    p, d = parameters['model']['params'], parameters['dataset']['params']
    inputs = layers.Input((d['seq_len'] * n_features,), name='inputs')
    x = _selected_inputs(inputs, parameters, d['seq_len'], n_features)
    width = int(p['d_model'])
    x = PositionalEncoding(name='positional_encoding')(
        layers.Dense(width, name='input_projection')(x))
    for block in range(int(p['layers'])):
        x = _transformer_block(x, width, int(p['num_heads']), int(p['ff_dim']),
                               float(p['dropout']), f'encoder_{block}')
    x = layers.GlobalAveragePooling1D(name='temporal_pooling')(x)
    return _compile(inputs, x, parameters, 'lightweight_transformer')


def _gated_residual(x, hidden, dropout, name):
    residual = x if x.shape[-1] == hidden else layers.Dense(hidden, name=f'{name}_skip')(x)
    value = layers.Dense(hidden, activation='elu', name=f'{name}_dense1')(x)
    value = layers.Dense(hidden, name=f'{name}_dense2')(layers.Dropout(dropout)(value))
    gate = layers.Dense(hidden, activation='sigmoid', name=f'{name}_gate')(value)
    value = layers.Multiply()([value, gate])
    return layers.LayerNormalization(name=f'{name}_norm')(residual + value)


def build_tft(parameters, n_features):
    """Historical-input TFT for point forecasts; no unavailable future covariates."""
    p, d = parameters['model']['params'], parameters['dataset']['params']
    hidden, dropout = int(p['hidden_size']), float(p['dropout'])
    inputs = layers.Input((d['seq_len'] * n_features,), name='inputs')
    raw = _selected_inputs(inputs, parameters, d['seq_len'], n_features)
    embeddings = [layers.Dense(hidden, activation='elu', name=f'variable_{i}')(
                  (raw[:, :, i:i + 1])) for i in range(n_features)]
    stacked = layers.Lambda(lambda tensors: tf.stack(tensors, axis=2),
                            name='variable_embeddings')(embeddings)
    weights = layers.Dense(n_features, activation='softmax',
                           name='variable_selection_weights')(raw)
    weights = layers.Lambda(lambda value: value[:, :, :, None])(weights)
    x = layers.Lambda(lambda values: tf.reduce_sum(values[0] * values[1], axis=2),
                      name='variable_selection')([stacked, weights])
    local = layers.LSTM(hidden, return_sequences=True, name='local_lstm')(x)
    x = _gated_residual(local + x, hidden, dropout, 'local_gate')
    x = _gated_residual(x, hidden, dropout, 'pre_attention')
    attended = layers.MultiHeadAttention(int(p['num_heads']),
        key_dim=max(1, hidden // int(p['num_heads'])), dropout=dropout,
        name='interpretable_attention')(x, x, use_causal_mask=True)
    x = _gated_residual(x + attended, hidden, dropout, 'attention_gate')
    x = layers.Lambda(lambda value: value[:, -1], name='last_context')(x)
    return _compile(inputs, x, parameters, 'historical_tft')


def build_modern_model(parameters, n_features):
    builders = {'tcn': build_tcn, 'transformer': build_transformer, 'tft': build_tft}
    return builders[parameters['model']['name']](parameters, n_features)
