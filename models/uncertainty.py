import numpy as np
import tensorflow as tf


def mc_predict(model, X, n_samples=100):
    X_t       = tf.constant(X, dtype=tf.float32)
    all_preds = []

    for _ in range(n_samples):
        preds = model(X_t, training=True).numpy()
        all_preds.append(preds)

    all_preds = np.stack(all_preds, axis=0)
    mean      = all_preds.mean(axis=0)
    std       = all_preds.std(axis=0)
    ci_lower  = np.percentile(all_preds, 2.5,  axis=0)
    ci_upper  = np.percentile(all_preds, 97.5, axis=0)

    return {
        "mean":      mean,
        "std":       std,
        "ci_lower":  ci_lower,
        "ci_upper":  ci_upper,
        "all_preds": all_preds,
    }


def uncertainty_metrics(unc_result, y_true):
    mean     = unc_result["mean"]
    ci_lower = unc_result["ci_lower"]
    ci_upper = unc_result["ci_upper"]
    results  = {}
    names    = ["SOH", "RUL", "SEI", "LLI", "LAM"]

    for i, name in enumerate(names):
        inside   = ((y_true[:, i] >= ci_lower[:, i]) &
                    (y_true[:, i] <= ci_upper[:, i]))
        coverage = float(inside.mean())
        width    = float((ci_upper[:, i] - ci_lower[:, i]).mean())
        mae      = float(np.abs(mean[:, i] - y_true[:, i]).mean())
        results[name] = {
            "PICP": round(coverage, 4),
            "MPIW": round(width,    5),
            "MAE":  round(mae,      5),
        }

    print("\n  Uncertainty Calibration (95% CI)")
    print(f"  {'Output':<8} {'Coverage':<12} {'CI Width':<12} {'MAE'}")
    print(f"  {'------':<8} {'--------':<12} {'--------':<12} {'---'}")
    for name, m in results.items():
        flag = " ok" if 0.90 <= m["PICP"] <= 0.99 else " !"
        print(f"  {name:<8} {m['PICP']:.4f}{flag:<8}   {m['MPIW']:.5f}      {m['MAE']:.5f}")

    return results


def compute_shap_values(model, X_train, X_test, feature_names, n_background=50):
    import shap

    np.random.seed(42)
    bg_idx  = np.random.choice(len(X_train), min(n_background, len(X_train)), replace=False)
    X_bg    = X_train[bg_idx].astype(np.float64)
    X_test_ = X_test[:50].astype(np.float64)

    def model_fn(x):
        return model(tf.constant(x, dtype=tf.float32), training=False).numpy()

    print("  Computing SHAP values (~30 seconds)...")
    explainer = shap.KernelExplainer(model_fn, X_bg)
    shap_vals = explainer.shap_values(X_test_, nsamples=50)

    output_names = ["SOH", "RUL_norm", "SEI_frac", "LLI_frac", "LAM_frac"]
    importance   = {}
    for i, out_name in enumerate(output_names):
        sv       = np.abs(shap_vals[i])
        mean_imp = sv.mean(axis=0)
        importance[out_name] = {
            feat: round(float(val), 6)
            for feat, val in zip(feature_names, mean_imp)
        }

    print("\n  SHAP Feature Importance — SOH")
    soh_imp = importance["SOH"]
    total   = sum(soh_imp.values()) + 1e-9
    for feat, val in sorted(soh_imp.items(), key=lambda x: -x[1]):
        pct = 100 * val / total
        print(f"  {feat:<20} {pct:5.1f}%  {'█' * int(pct/4)}")

    return {
        "shap_values":   shap_vals,
        "importance":    importance,
        "output_names":  output_names,
        "feature_names": feature_names,
        "X_test_used":   X_test_,
    }