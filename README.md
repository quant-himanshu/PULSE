# PULSE: Physics-Unified Lifetime & Safety Engine

> First physics-causal AI system for EV battery lifecycle management using Thermodynamic Causal Operators (TCOs)

## Results (Real NASA Data)
| Model | SOH MAE | R2 | Mode Accuracy |
|-------|---------|-----|---------------|
| XGBoost | 0.0021 | 0.9731 | - |
| LSTM | 0.0098 | 0.4129 | 84.4% |
| PULSE (ours) | 0.0081 | 0.9849 | 100% |

## Novel Contribution
Thermodynamic Causal Operators (TCOs) enforce physical causal ordering of battery degradation mechanisms as differentiable loss penalties inside a PINN.

## Features
- Physics-Informed Neural Network + TCO constraints
- Degradation mode identification (SEI / LLI / LAM)
- Monte Carlo Dropout uncertainty quantification
- Thermal runaway early warning system
- Autonomous second-life routing
- EU Battery Regulation 2023/1542 compliant digital passports

## Quick Start
pip install tensorflow deepxde scikit-learn xgboost shap pandas numpy matplotlib scipy
python validate.py --epochs 500

## Dataset
NASA Ames Prognostics Battery Dataset (B0005, B0006, B0007, B0018)

## Author
Himanshu Sharma | Automobile & EV Engineering | AMU
