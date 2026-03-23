import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import tensorflow as tf
import warnings
warnings.filterwarnings("ignore")


class XGBoostBaseline:
    def __init__(self):
        self.model = MultiOutputRegressor(
            xgb.XGBRegressor(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=0,
            ),
            n_jobs=-1,
        )
        self.name = "XGBoost"

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)


def build_lstm_baseline(seq_len=10, n_features=4, n_outputs=5):
    inputs  = tf.keras.Input(shape=(seq_len, n_features))
    x       = tf.keras.layers.LSTM(128, return_sequences=True)(inputs)
    x       = tf.keras.layers.Dropout(0.1)(x)
    x       = tf.keras.layers.LSTM(64)(x)
    x       = tf.keras.layers.Dropout(0.1)(x)
    x       = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(n_outputs, activation="sigmoid")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="LSTM_Baseline")


def make_sequences(X, y, seq_len=10):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


class LSTMBaseline:
    def __init__(self, seq_len=10):
        self.seq_len = seq_len
        self.model   = None
        self.name    = "LSTM"

    def fit(self, X_train, y_train, epochs=150, batch_size=32):
        X_seq, y_seq = make_sequences(X_train, y_train, self.seq_len)
        self.model   = build_lstm_baseline(self.seq_len, X_train.shape[1], y_train.shape[1])
        self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="mse")
        self.model.fit(
            X_seq, y_seq, epochs=epochs, batch_size=batch_size,
            validation_split=0.1, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)]
        )

    def predict(self, X):
        X_seq, _ = make_sequences(X, np.zeros((len(X), 5)), self.seq_len)
        return self.model.predict(X_seq, verbose=0)


def evaluate_baseline(y_pred, y_true, stats, name):
    n      = min(len(y_pred), len(y_true))
    y_pred = y_pred[:n]
    y_true = y_true[-n:]

    soh_mae  = float(mean_absolute_error(y_true[:, 0], y_pred[:, 0]))
    soh_rmse = float(np.sqrt(np.mean((y_pred[:, 0] - y_true[:, 0])**2)))
    soh_r2   = float(r2_score(y_true[:, 0], y_pred[:, 0]))

    rul_rng  = stats["RUL"]["max"] - stats["RUL"]["min"] + 1e-9
    rul_mae  = float(mean_absolute_error(
        y_true[:, 1] * rul_rng + stats["RUL"]["min"],
        y_pred[:, 1] * rul_rng + stats["RUL"]["min"]
    ))
    mode_acc = float(np.mean(
        np.argmax(y_pred[:, 2:5], axis=1) == np.argmax(y_true[:, 2:5], axis=1)
    ))

    return {
        "model": name,
        "SOH_MAE": round(soh_mae, 5), "SOH_RMSE": round(soh_rmse, 5),
        "SOH_R2": round(soh_r2, 4), "RUL_MAE_cycles": round(rul_mae, 2),
        "DegMode_Acc": round(mode_acc, 4),
        "has_physics": False,
    }


def run_all_baselines(X_train, y_train, X_test, y_test, stats):
    results = []

    print("  Training XGBoost baseline...")
    xgb_model = XGBoostBaseline()
    xgb_model.fit(X_train, y_train)
    xgb_pred    = xgb_model.predict(X_test)
    xgb_metrics = evaluate_baseline(xgb_pred, y_test, stats, "XGBoost")
    results.append(xgb_metrics)
    print(f"    XGBoost SOH MAE: {xgb_metrics['SOH_MAE']:.4f}")

    print("  Training LSTM baseline...")
    lstm_model = LSTMBaseline(seq_len=10)
    lstm_model.fit(X_train, y_train, epochs=150)
    lstm_pred    = lstm_model.predict(X_test)
    lstm_metrics = evaluate_baseline(lstm_pred, y_test, stats, "LSTM")
    results.append(lstm_metrics)
    print(f"    LSTM SOH MAE: {lstm_metrics['SOH_MAE']:.4f}")

    return results, {"xgb": xgb_model, "lstm": lstm_model}