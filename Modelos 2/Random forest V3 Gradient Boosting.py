# ================================
# 1. IMPORTAR LIBRERÍAS
# ================================
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import warnings
warnings.filterwarnings('ignore')  # Para evitar muchos warnings

# ================================
# 2. CARGAR Y PREPROCESAR DATOS
# ================================
file_path = "dataset2020-2025actuliazando.csv"
df = pd.read_csv(file_path)

# Limpiar columnas
df.columns = df.columns.str.strip()

# Eliminar columnas/filas innecesarias
df = df.drop(columns=['timestamp'], errors='ignore')
df = df.dropna()

# Variables de interés
variables_filtrar = ['Temperature [2m]', 'Precipitation Total', 'Cloud Cover Total']
df = df[(df[variables_filtrar] != 0).all(axis=1)]
df = df.dropna(axis=1)

# Variables X e y
X = df[variables_filtrar]
y = df['Cloud Cover Total']

# ================================
# 3. DIVIDIR Y ESCALAR DATOS
# ================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ================================
# 4. ENTRENAR MODELOS GRADIENT BOOSTING
# ================================

# Modelo 1: XGBoost
xgb = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=0)
xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)

# Modelo 2: LightGBM
lgb = LGBMRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=0)
lgb.fit(X_train_scaled, y_train)
y_pred_lgb = lgb.predict(X_test_scaled)

# Modelo 3: CatBoost (sin output)
cat = CatBoostRegressor(verbose=0, n_estimators=200, learning_rate=0.1, max_depth=4, random_state=0)
cat.fit(X_train_scaled, y_train)
y_pred_cat = cat.predict(X_test_scaled)

# ================================
# 5. EVALUACIÓN DE LOS MODELOS
# ================================

def evaluate(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"\n🔍 {model_name}")
    print(f" MAE : {mae:.4f}")
    print(f" MSE : {mse:.4f}")
    print(f" R²  : {r2:.4f}")
    return {'model': model_name, 'mae': mae, 'mse': mse, 'r2': r2}

results = []
results.append(evaluate(y_test, y_pred_xgb, "XGBoost"))
results.append(evaluate(y_test, y_pred_lgb, "LightGBM"))
results.append(evaluate(y_test, y_pred_cat, "CatBoost"))

# ================================
# 6. VISUALIZACIÓN DEL MEJOR MODELO
# ================================
# Seleccionar el mejor por R²
best = max(results, key=lambda x: x['r2'])
if best['model'] == "XGBoost":
    y_pred_best = y_pred_xgb
elif best['model'] == "LightGBM":
    y_pred_best = y_pred_lgb
else:
    y_pred_best = y_pred_cat

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_best, alpha=0.5, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Valores reales')
plt.ylabel('Valores predichos')
plt.title(f'{best["model"]}: Valores reales vs. predichos')
plt.grid(True)
plt.tight_layout()
plt.show()
