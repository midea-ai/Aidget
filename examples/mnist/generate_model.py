# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Export an untrained, randomly initialized LeNet-5 model for the tutorial."""

import argparse
from pathlib import Path

import tensorflow as tf


def build_model(seed=42):
    """The original Aidget LeNet structure, with fixed batch size and FP32 weights."""
    tf.keras.utils.set_random_seed(seed)
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(32, 32, 1), batch_size=1, name="image"),
            tf.keras.layers.Conv2D(6, 5, activation="tanh", padding="valid"),
            tf.keras.layers.AveragePooling2D(pool_size=2, strides=2),
            tf.keras.layers.Conv2D(16, 5, activation="tanh", padding="valid"),
            tf.keras.layers.AveragePooling2D(pool_size=2, strides=2),
            tf.keras.layers.Conv2D(120, 5, activation="tanh", padding="valid"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(84, activation="tanh"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="lenet5_random",
    )


def export_model(output, seed=42):
    model = build_model(seed)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    data = converter.convert()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"Saved {output} ({len(data):,} bytes; seed={seed}).")
    print("Random weights; no training or dataset. Not a digit recognizer.")
    print(f"TensorFlow {tf.__version__}; input FLOAT32 [1, 32, 32, 1]; output [1, 10].")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("lenet5_random.tflite"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    export_model(args.output, args.seed)


if __name__ == "__main__":
    main()
