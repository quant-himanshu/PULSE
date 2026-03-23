import tensorflow as tf

TCO_WEIGHTS = {
    "sei_monotonic":     2.0,
    "lam_sei_coupling":  1.5,
    "lli_thermal":       1.5,
    "soh_monotonic":     3.0,
    "mode_sum_unity":    2.0,
    "rul_soh_coupling":  2.0,
    "capacity_fade":     1.0,
}

class ThermodynamicCausalOperators:
    def __init__(self, weights=None):
        self.w = weights or TCO_WEIGHTS

    def sei_monotonicity_loss(self, sei_pred, cycle_norm):
        idx      = tf.argsort(cycle_norm[:, 0])
        sei_sort = tf.gather(sei_pred, idx)
        dsei     = sei_sort[1:] - sei_sort[:-1]
        return tf.reduce_mean(tf.nn.relu(-dsei))

    def lam_sei_causal_loss(self, lam_pred, sei_pred):
        return tf.reduce_mean(tf.nn.relu(lam_pred - 0.80 * sei_pred))

    def lli_thermal_activation_loss(self, lli_pred, temp_norm):
        T_cold_mask = tf.cast(temp_norm < 0.2, tf.float32)
        return tf.reduce_mean(T_cold_mask * tf.nn.relu(lli_pred - 0.05))

    def soh_monotonicity_loss(self, soh_pred, cycle_norm):
        idx      = tf.argsort(cycle_norm[:, 0])
        soh_sort = tf.gather(soh_pred, idx)
        dsoh     = soh_sort[1:] - soh_sort[:-1]
        return tf.reduce_mean(tf.nn.relu(dsoh))

    def mode_sum_unity_loss(self, sei_pred, lam_pred, lli_pred):
        return tf.reduce_mean(tf.square(sei_pred + lam_pred + lli_pred - 1.0))

    def rul_soh_coupling_loss(self, rul_pred, soh_pred):
        idx      = tf.argsort(soh_pred[:, 0], direction="DESCENDING")
        rul_sort = tf.gather(rul_pred, idx)
        drul     = rul_sort[1:] - rul_sort[:-1]
        return tf.reduce_mean(tf.nn.relu(drul))

    def thermodynamic_feasibility_loss(self, soh_pred):
        return (tf.reduce_mean(tf.nn.relu(-soh_pred)) +
                tf.reduce_mean(tf.nn.relu(soh_pred - 1.0)))

    def total_penalty(self, y_pred, X_batch):
        soh_pred   = y_pred[:, 0:1]
        rul_pred   = y_pred[:, 1:2]
        sei_pred   = y_pred[:, 2:3]
        lli_pred   = y_pred[:, 3:4]
        lam_pred   = y_pred[:, 4:5]
        cycle_norm = X_batch[:, 0:1]
        temp_norm  = X_batch[:, 1:2]
        w = self.w
        return (
            w["sei_monotonic"]    * self.sei_monotonicity_loss(sei_pred, cycle_norm)
          + w["lam_sei_coupling"] * self.lam_sei_causal_loss(lam_pred, sei_pred)
          + w["lli_thermal"]      * self.lli_thermal_activation_loss(lli_pred, temp_norm)
          + w["soh_monotonic"]    * self.soh_monotonicity_loss(soh_pred, cycle_norm)
          + w["mode_sum_unity"]   * self.mode_sum_unity_loss(sei_pred, lam_pred, lli_pred)
          + w["rul_soh_coupling"] * self.rul_soh_coupling_loss(rul_pred, soh_pred)
          + w["capacity_fade"]    * self.thermodynamic_feasibility_loss(soh_pred)
        )

    def penalty_breakdown(self, y_pred, X_batch):
        soh_pred   = y_pred[:, 0:1]
        rul_pred   = y_pred[:, 1:2]
        sei_pred   = y_pred[:, 2:3]
        lli_pred   = y_pred[:, 3:4]
        lam_pred   = y_pred[:, 4:5]
        cycle_norm = X_batch[:, 0:1]
        temp_norm  = X_batch[:, 1:2]
        w = self.w
        return {
            "sei_monotonic":    float(w["sei_monotonic"]    * self.sei_monotonicity_loss(sei_pred, cycle_norm)),
            "lam_sei_coupling": float(w["lam_sei_coupling"] * self.lam_sei_causal_loss(lam_pred, sei_pred)),
            "lli_thermal":      float(w["lli_thermal"]      * self.lli_thermal_activation_loss(lli_pred, temp_norm)),
            "soh_monotonic":    float(w["soh_monotonic"]    * self.soh_monotonicity_loss(soh_pred, cycle_norm)),
            "mode_sum_unity":   float(w["mode_sum_unity"]   * self.mode_sum_unity_loss(sei_pred, lam_pred, lli_pred)),
            "rul_soh_coupling": float(w["rul_soh_coupling"] * self.rul_soh_coupling_loss(rul_pred, soh_pred)),
            "capacity_fade":    float(w["capacity_fade"]    * self.thermodynamic_feasibility_loss(soh_pred)),
        }