# ============================================
# 📦 LIBRERÍAS
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import warnings
warnings.filterwarnings('ignore')

# ============================================
# 📁 CARGA Y LIMPIEZA DE DATOS
# ============================================
file_path = "dataset2020-2025actuliazando.csv"
df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()
df = df.drop(columns=['timestamp'], errors='ignore')
df = df.dropna()

# Variables de entrada y salida
variables = [
    'Cloud CAPE [180-0 mb above gnd]',
    'Temperature [700mb]',
    'Wind Speed [500 mb]',
    'Wind Speed [10m]',
    'Wind Speed [100m]',
    'Precipitation Relative Humidity [2m]',  
    'Cloud Cover Total'
]
target = 'Wind Gust'

# Filtrar datos positivos
df = df[(df[variables + [target]] > 0).all(axis=1)].reset_index(drop=True)

# ============================================
# 🧪 TRANSFORMACIÓN LOGARÍTMICA
# ============================================
X = np.log1p(df[variables])
y = np.log1p(df[target])

# División
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Escalado
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# 🌲 MODELOS GRADIENT BOOSTING
# ============================================

# XGBoost
xgb = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=0)
xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)

# LightGBM
lgb = LGBMRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=0)
lgb.fit(X_train_scaled, y_train)
y_pred_lgb = lgb.predict(X_test_scaled)

# CatBoost
cat = CatBoostRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, verbose=0, random_state=0)
cat.fit(X_train_scaled, y_train)
y_pred_cat = cat.predict(X_test_scaled)

# ============================================
# 📈 EVALUACIÓN DE MODELOS
# ============================================

def evaluate_model(y_true_log, y_pred_log, model_name):
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"\n📊 {model_name}")
    print(f" MAE : {mae:.4f}")
    print(f" MSE : {mse:.4f}")
    print(f" R²  : {r2:.4f}")
    return {'model': model_name, 'mae': mae, 'mse': mse, 'r2': r2, 'y_pred': y_pred}

results = []
results.append(evaluate_model(y_test, y_pred_xgb, "XGBoost"))
results.append(evaluate_model(y_test, y_pred_lgb, "LightGBM"))
results.append(evaluate_model(y_test, y_pred_cat, "CatBoost"))

# ============================================
# 📊 VISUALIZACIÓN DEL MEJOR MODELO
# ============================================

best = max(results, key=lambda x: x['r2'])
y_test_original = np.expm1(y_test)

# Scatter plot
plt.figure(figsize=(8,6))
plt.scatter(y_test_original, best['y_pred'], alpha=0.5)
plt.plot([y_test_original.min(), y_test_original.max()], [y_test_original.min(), y_test_original.max()], 'r--')
plt.xlabel("Valores reales")
plt.ylabel("Valores predichos")
plt.title(f"Regresión Boosting: {best['model']}")
plt.grid(True)
plt.tight_layout()
plt.show()

# Histograma de residuos
residuos = y_test_original - best['y_pred']
plt.figure(figsize=(8,6))
sns.histplot(residuos, bins=30, kde=True, color="purple")
plt.axvline(0, color='red', linestyle='dashed')
plt.title("Distribución de residuos")
plt.xlabel("Error (Residuo)")
plt.ylabel("Frecuencia")
plt.grid()
plt.tight_layout()
plt.show()

# ============================================
# 📌 IMPORTANCIA DE VARIABLES
# ============================================

importances = None
if best['model'] == "XGBoost":
    importances = xgb.feature_importances_
elif best['model'] == "LightGBM":
    importances = lgb.feature_importances_
elif best['model'] == "CatBoost":
    importances = cat.get_feature_importance()

plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=variables)
plt.title(f"Importancia de Variables - {best['model']}")
plt.xlabel("Importancia")
plt.grid()
plt.tight_layout()
plt.show()
