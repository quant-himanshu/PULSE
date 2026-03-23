import tensorflow as tf
import numpy as np
import os
import json
from models.tco import ThermodynamicCausalOperators


def build_pinn(input_dim=4, output_dim=5, hidden_layers=6, hidden_units=128, dropout_rate=0.05):
    inputs = tf.keras.Input(shape=(input_dim,), name="battery_state")
    x = tf.keras.layers.Dense(hidden_units, name="encoder")(inputs)
    x = tf.keras.layers.LayerNormalization(name="enc_norm")(x)
    x = tf.keras.layers.Activation("tanh", name="enc_act")(x)

    for i in range(hidden_layers):
        residual = x
        x = tf.keras.layers.Dense(hidden_units, name=f"res{i}_fc1")(x)
        x = tf.keras.layers.LayerNormalization(name=f"res{i}_norm1")(x)
        x = tf.keras.layers.Activation("tanh", name=f"res{i}_act1")(x)
        x = tf.keras.layers.Dense(hidden_units, name=f"res{i}_fc2")(x)
        x = tf.keras.layers.LayerNormalization(name=f"res{i}_norm2")(x)
        x = tf.keras.layers.Add(name=f"res{i}_add")([x, residual])
        x = tf.keras.layers.Activation("tanh", name=f"res{i}_act2")(x)
        if dropout_rate > 0:
            x = tf.keras.layers.Dropout(dropout_rate, name=f"res{i}_drop")(x)

    soh   = tf.keras.layers.Dense(32, activation="tanh", name="soh_pre")(x)
    soh   = tf.keras.layers.Dense(1, activation="sigmoid", name="soh")(soh)
    rul   = tf.keras.layers.Dense(32, activation="tanh", name="rul_pre")(x)
    rul   = tf.keras.layers.Dense(1, activation="sigmoid", name="rul")(rul)
    modes = tf.keras.layers.Dense(64, activation="tanh", name="modes_pre")(x)
    modes = tf.keras.layers.Dense(3, activation="softmax", name="modes")(modes)
    sei   = tf.keras.layers.Lambda(lambda t: t[:, 0:1], name="sei")(modes)
    lli   = tf.keras.layers.Lambda(lambda t: t[:, 1:2], name="lli")(modes)
    lam   = tf.keras.layers.Lambda(lambda t: t[:, 2:3], name="lam")(modes)
    outputs = tf.keras.layers.Concatenate(name="outputs")([soh, rul, sei, lli, lam])

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="PULSE_PINN")


class PULSETrainer:
    def __init__(self, model, tco, learning_rate=1e-3, lambda_tco=1.0, tco_anneal=True):
        self.model      = model
        self.tco        = tco
        self.lambda_tco = lambda_tco
        self.tco_anneal = tco_anneal
        self.optimizer  = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
        self.train_history = {
            "data_loss": [], "tco_loss": [], "total_loss": [],
            "val_mae_soh": [], "val_mae_rul": [],
        }

    def _get_lambda(self, epoch, total_epochs):
        if not self.tco_anneal:
            return self.lambda_tco
        warmup = int(0.30 * total_epochs)
        if epoch < warmup:
            return self.lambda_tco * (0.1 + 0.9 * epoch / warmup)
        return self.lambda_tco

    @tf.function
    def _train_step(self, X_batch, y_batch, lam):
        with tf.GradientTape() as tape:
            y_pred     = self.model(X_batch, training=True)
            data_loss  = tf.reduce_mean(tf.square(y_pred - y_batch))
            tco_loss   = self.tco.total_penalty(y_pred, X_batch)
            total_loss = data_loss + lam * tco_loss
        grads = tape.gradient(total_loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return data_loss, tco_loss, total_loss

    def train(self, X_train, y_train, X_val, y_val,
              epochs=500, batch_size=64, patience=40, save_dir="models/checkpoints"):
        os.makedirs(save_dir, exist_ok=True)
        best_val_mae = float("inf")
        patience_ctr = 0
        n_batches    = max(1, len(X_train) // batch_size)
        X_train_t    = tf.constant(X_train, dtype=tf.float32)
        y_train_t    = tf.constant(y_train, dtype=tf.float32)
        X_val_t      = tf.constant(X_val,   dtype=tf.float32)

        print(f"\n{'='*60}")
        print(f"  PULSE PINN Training | Epochs: {epochs} | Batch: {batch_size}")
        print(f"{'='*60}")

        for epoch in range(epochs):
            lam     = tf.constant(self._get_lambda(epoch, epochs), dtype=tf.float32)
            idx     = np.random.permutation(len(X_train))
            X_shuf  = tf.gather(X_train_t, idx)
            y_shuf  = tf.gather(y_train_t, idx)
            epoch_data_loss = epoch_tco_loss = epoch_total_loss = 0.0

            for b in range(n_batches):
                start = b * batch_size
                end   = min(start + batch_size, len(X_train))
                d, t, tot = self._train_step(X_shuf[start:end], y_shuf[start:end], lam)
                epoch_data_loss  += float(d)
                epoch_tco_loss   += float(t)
                epoch_total_loss += float(tot)

            epoch_data_loss  /= n_batches
            epoch_tco_loss   /= n_batches
            epoch_total_loss /= n_batches

            y_val_pred  = self.model(X_val_t, training=False).numpy()
            val_mae_soh = float(np.mean(np.abs(y_val_pred[:, 0] - y_val[:, 0])))
            val_mae_rul = float(np.mean(np.abs(y_val_pred[:, 1] - y_val[:, 1])))

            self.train_history["data_loss"].append(epoch_data_loss)
            self.train_history["tco_loss"].append(epoch_tco_loss)
            self.train_history["total_loss"].append(epoch_total_loss)
            self.train_history["val_mae_soh"].append(val_mae_soh)
            self.train_history["val_mae_rul"].append(val_mae_rul)

            if (epoch + 1) % 50 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1:4d}/{epochs} | Data: {epoch_data_loss:.5f} | "
                      f"TCO: {epoch_tco_loss:.5f} | Val SOH MAE: {val_mae_soh:.4f} | "
                      f"λ: {float(lam):.3f}")

            if val_mae_soh < best_val_mae:
                best_val_mae = val_mae_soh
                patience_ctr = 0
                self.model.save_weights(f"{save_dir}/best_weights.weights.h5")
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    print(f"\n  Early stopping at epoch {epoch+1}. Best SOH MAE: {best_val_mae:.4f}")
                    break

        self.model.load_weights(f"{save_dir}/best_weights.weights.h5")
        print(f"\n  Training complete. Best val SOH MAE: {best_val_mae:.4f}")
        with open(f"{save_dir}/training_history.json", "w") as f:
            json.dump(self.train_history, f, indent=2)
        return self.train_history


def evaluate_model(model, X_test, y_test, stats):
    y_pred   = model.predict(X_test, verbose=0)
    soh_mae  = float(np.mean(np.abs(y_pred[:, 0] - y_test[:, 0])))
    soh_rmse = float(np.sqrt(np.mean((y_pred[:, 0] - y_test[:, 0])**2)))
    soh_r2   = float(1 - np.sum((y_pred[:, 0] - y_test[:, 0])**2) /
                         (np.sum((y_test[:, 0] - y_test[:, 0].mean())**2) + 1e-9))
    rul_rng  = stats["RUL"]["max"] - stats["RUL"]["min"] + 1e-9
    rul_pred = y_pred[:, 1] * rul_rng + stats["RUL"]["min"]
    rul_true = y_test[:, 1] * rul_rng + stats["RUL"]["min"]
    rul_mae  = float(np.mean(np.abs(rul_pred - rul_true)))
    mode_acc = float(np.mean(np.argmax(y_pred[:, 2:5], axis=1) == np.argmax(y_test[:, 2:5], axis=1)))

    print("\n" + "="*50)
    print("  PULSE Evaluation Results")
    print("="*50)
    print(f"  SOH MAE: {soh_mae:.4f} | RMSE: {soh_rmse:.4f} | R²: {soh_r2:.4f}")
    print(f"  RUL MAE: {rul_mae:.1f} cycles")
    print(f"  Mode Accuracy: {mode_acc*100:.1f}%")
    print("="*50)

    return {
        "SOH_MAE": round(soh_mae, 5), "SOH_RMSE": round(soh_rmse, 5),
        "SOH_R2": round(soh_r2, 4), "RUL_MAE_cycles": round(rul_mae, 2),
        "DegMode_Acc": round(mode_acc, 4),
    }