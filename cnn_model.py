"""
Module 3: CNN Base Model Module
"""

import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def build_base_cnn(input_shape, learning_rate=0.001):
    """
    Build and compile a base 1D-CNN regression model.

    Args:
        input_shape (tuple): Shape of a single input sample, e.g. (10, 7).
        learning_rate (float): Learning rate for the Adam optimizer.

    Returns:
        tf.keras.Model: Compiled Keras model.
    """
    inputs = Input(shape=input_shape)

    x = Conv1D(filters=32, kernel_size=3, padding="same", activation="relu", name="conv1")(inputs)
    x = MaxPooling1D(pool_size=2, name="pool1")(x)

    x = Conv1D(filters=64, kernel_size=3, padding="same", activation="relu", name="conv2")(x)
    x = MaxPooling1D(pool_size=2, name="pool2")(x)

    x = Conv1D(filters=128, kernel_size=3, padding="same", activation="relu", name="conv3")(x)

    x = Flatten(name="flatten")(x)

    outputs = Dense(1, name="dense_out")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def set_trainable_layers(model, trainable_layer_names):
    """
    Set the trainability of model layers by name.

    Args:
        model (tf.keras.Model): The Keras model to modify.
        trainable_layer_names (list[str]): Names of layers that should be trainable.
            All other layers will be frozen.
    """
    for layer in model.layers:
        layer.trainable = layer.name in trainable_layer_names


def get_model_summary_dict(model):
    """
    Return a summary dictionary for the given model.

    Args:
        model (tf.keras.Model): A compiled Keras model.

    Returns:
        dict: Contains input_shape, output_shape, total_params,
              trainable_params, and layer_names.
    """
    total_params = model.count_params()
    trainable_params = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )
    return {
        "input_shape": tuple(model.input_shape),
        "output_shape": tuple(model.output_shape),
        "total_params": total_params,
        "trainable_params": int(trainable_params),
        "layer_names": [layer.name for layer in model.layers if not isinstance(layer, tf.keras.layers.InputLayer)],
    }
