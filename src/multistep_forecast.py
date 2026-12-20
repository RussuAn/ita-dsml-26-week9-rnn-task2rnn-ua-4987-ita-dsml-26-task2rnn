from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def make_windows(series: np.ndarray, window: int, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    series = np.asarray(series, dtype=np.float32)
    if series.ndim != 1:
        raise ValueError("series must be one-dimensional")
    if not np.isfinite(series).all():
        raise ValueError("series must contain only finite values")
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool) or window < 1:
        raise ValueError("window must be a positive integer")
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if window + horizon > len(series):
        raise ValueError("series is too short for the requested window and horizon")

    n_samples = len(series) - window - horizon + 1
    X = np.empty((n_samples, window, 1), dtype=np.float32)
    y = np.empty((n_samples, horizon), dtype=np.float32)
    for i in range(n_samples):
        X[i, :, 0] = series[i : i + window]
        y[i, :] = series[i + window : i + window + horizon]
    return X, y


def time_split(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 3:
        raise ValueError("X must have shape (N, window, features)")
    if y.ndim not in (1, 2):
        raise ValueError("y must have 1 or 2 dimensions")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples")
    if len(X) < 3:
        raise ValueError("at least 3 samples are required")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must contain only finite values")
    if not np.isfinite(train_frac) or not np.isfinite(val_frac):
        raise ValueError("split fractions must be finite")
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("invalid train_frac or val_frac")

    n = len(X)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)
    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError("each split must contain at least one sample")
    return (
        (X[:train_end], y[:train_end]),
        (X[train_end:val_end], y[train_end:val_end]),
        (X[val_end:], y[val_end:]),
    )


def build_model(
    window: int,
    output_dim: int,
    n_units: int = 64,
    dense_units: int = 32,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    for name, value in (("window", window), ("output_dim", output_dim),
                        ("n_units", n_units), ("dense_units", dense_units)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, 1)),
        tf.keras.layers.LSTM(n_units),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(dense_units, activation="relu"),
        tf.keras.layers.Dense(output_dim),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_model(
    series: np.ndarray,
    window: int,
    horizon: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    epochs: int = 25,
    batch_size: int = 64,
    seed: int = 42,
    verbose: int = 0,
) -> Tuple[tf.keras.Model, np.ndarray, np.ndarray]:
    if not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    tf.keras.utils.set_random_seed(seed)
    X, y = make_windows(series, window=window, horizon=horizon)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = time_split(
        X, y, train_frac=train_frac, val_frac=val_frac
    )
    model = build_model(window=window, output_dim=horizon)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[early_stopping],
        verbose=verbose,
    )
    return model, X_test, y_test


def recursive_rollout_one_step(
    model: tf.keras.Model,
    init_window: np.ndarray,
    horizon: int = 100,
) -> np.ndarray:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    window = np.asarray(init_window, dtype=np.float32).reshape(-1)
    if window.size == 0 or not np.isfinite(window).all():
        raise ValueError("init_window must be non-empty and finite")
    forecast = []
    for _ in range(horizon):
        prediction = np.asarray(
            model.predict(window.reshape(1, -1, 1), verbose=0)
        ).reshape(-1)
        if prediction.size < 1:
            raise ValueError("model returned an empty prediction")
        next_value = float(prediction[0])
        forecast.append(next_value)
        window = np.append(window[1:], next_value)
    return np.asarray(forecast, dtype=np.float32)


def recursive_rollout_k_step_stride_k(
    model: tf.keras.Model,
    init_window: np.ndarray,
    k: int = 20,
    horizon: int = 100,
) -> np.ndarray:
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    window = np.asarray(init_window, dtype=np.float32).reshape(-1)
    if window.size == 0 or not np.isfinite(window).all():
        raise ValueError("init_window must be non-empty and finite")
    forecast = []
    while len(forecast) < horizon:
        block = np.asarray(
            model.predict(window.reshape(1, -1, 1), verbose=0)
        ).reshape(-1)
        if block.size < k:
            raise ValueError(f"model must return at least k={k} values")
        block = block[:min(k, horizon - len(forecast))]
        forecast.extend(block.tolist())
        window = np.concatenate([window, block])[-window.size:]
    return np.asarray(forecast, dtype=np.float32)


def recursive_rollout_k_step_stride_1(
    model: tf.keras.Model,
    init_window: np.ndarray,
    k: int = 20,
    horizon: int = 100,
) -> np.ndarray:
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    window = np.asarray(init_window, dtype=np.float32).reshape(-1)
    if window.size == 0 or not np.isfinite(window).all():
        raise ValueError("init_window must be non-empty and finite")
    forecast = []
    for _ in range(horizon):
        prediction = np.asarray(
            model.predict(window.reshape(1, -1, 1), verbose=0)
        ).reshape(-1)
        if prediction.size < k:
            raise ValueError(f"model must return at least k={k} values")
        next_value = float(prediction[0])
        forecast.append(next_value)
        window = np.append(window[1:], next_value)
    return np.asarray(forecast, dtype=np.float32)
    

def horizon_errors(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred)}


def plot_rollouts(y_true: np.ndarray, preds: Dict[str, np.ndarray]) -> None:
    plt.figure(figsize=(12, 4))
    plt.plot(y_true, label="true", linewidth=2)
    for name, y_hat in preds.items():
        plt.plot(y_hat, label=name, alpha=0.9)
    plt.grid(True)
    plt.legend()
    plt.title("Multi-step rollout comparison")
    plt.show()


def _make_series(n: int = 2500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float32)
    x = 0.0009 * t + 2.0 * np.sin(2 * np.pi * t / 50.0) + 0.8 * np.sin(2 * np.pi * t / 16.0)
    x += rng.normal(0, 0.2, size=n).astype(np.float32)
    return x.astype(np.float32)


def demo() -> None:
    tf.keras.utils.set_random_seed(123)

    series = _make_series(n=2600, seed=123)
    window = 40
    k = 20
    H = 100

    one_model, X_test_1, y_test_1 = train_model(series, window=window, horizon=1, epochs=15, seed=123, verbose=0)
    k_model, X_test_k, y_test_k = train_model(series, window=window, horizon=k, epochs=15, seed=123, verbose=0)

    init_window = series[-(window + H) : -H]
    y_true = series[-H:]

    pred_1 = recursive_rollout_one_step(one_model, init_window, horizon=H)
    pred_k20 = recursive_rollout_k_step_stride_k(k_model, init_window, k=k, horizon=H)
    pred_k1 = recursive_rollout_k_step_stride_1(k_model, init_window, k=k, horizon=H)

    preds = {
        "one-step (stride=1)": pred_1,
        "K-step=20 (stride=20)": pred_k20,
        "K-step=20 (stride=1, use first)": pred_k1,
    }

    for name, y_hat in preds.items():
        print(name, horizon_errors(y_true, y_hat))

    plot_rollouts(y_true, preds)


if __name__ == "__main__":
    demo()