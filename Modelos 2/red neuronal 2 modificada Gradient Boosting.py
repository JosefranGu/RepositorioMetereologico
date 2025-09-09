# ============================================
# 📦 LIBRERÍAS
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam

import warnings
warnings.filterwarnings('ignore')

# ============================================
# 📁 CARGAR Y LIMPIAR DATOS
# ============================================
csv_path = 'dataset2020-2025actuliazando.csv'
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

df = df.drop(columns=['timestamp'], errors='ignore')
df = df.dropna()

# Filtrado por valores positivos
variables_filtrar = [
    'Temperature [2m]',
    'Temperature [900mb]',
    'Precipitation Relative Humidity [2m]',
    'Cloud Cover Total',
    'Cloud Cover Low [low cld lay]',
    'Cloud CAPE [180-0 mb above gnd]',
    'Wind Speed [10m]',
    'Wind Speed [500 mb]',
    'Radiation Diffuse Shortwave Radiation',
    'Radiation Direct Shortwave Radiation',
    'Radiation Sunshine Duration'
]

objetivo = 'Radiation Shortwave Radiation'

df = df[(df[variables_filtrar + [objetivo]] > 0).all(axis=1)]
df = df.reset_index(drop=True)
print(f"✅ Filas después de limpieza: {df.shape[0]}")

# ============================================
# 🧪 VARIABLES (log-transformación)
# ============================================
X = np.log1p(df[variables_filtrar])
y = np.log1p(df[objetivo])

# Eliminar filas nulas post-transformación
XY = pd.concat([X, y], axis=1).dropna()
X = XY[variables_filtrar]
y = XY[objetivo]

# ============================================
# 🔄 SPLIT + ESCALADO
# ============================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# 🧠 RED NEURONAL
# ============================================
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

history = model.fit(X_train_scaled, y_train, epochs=300, batch_size=64, validation_data=(X_test_scaled, y_test), verbose=0)
y_pred_nn = model.predict(X_test_scaled).flatten()

# ============================================
# 🌲 XGBOOST / LIGHTGBM / CATBOOST
# ============================================

xgb = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=0)
xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)

lgb = LGBMRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=0)
lgb.fit(X_train_scaled, y_train)
y_pred_lgb = lgb.predict(X_test_scaled)

cat = CatBoostRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, verbose=0, random_state=0)
cat.fit(X_train_scaled, y_train)
y_pred_cat = cat.predict(X_test_scaled)

# ============================================
# 📈 EVALUACIÓN DE TODOS LOS MODELOS
# ============================================

def evaluate_and_print(y_true_log, y_pred_log, model_name):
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
results.append(evaluate_and_print(y_test, y_pred_nn, "Red Neuronal"))
results.append(evaluate_and_print(y_test, y_pred_xgb, "XGBoost"))
results.append(evaluate_and_print(y_test, y_pred_lgb, "LightGBM"))
results.append(evaluate_and_print(y_test, y_pred_cat, "CatBoost"))

# ============================================
# 📉 VISUALIZACIÓN DEL MEJOR MODELO
# ============================================

best = max(results, key=lambda x: x['r2'])
y_true_original = np.expm1(y_test)

plt.figure(figsize=(8, 6))
plt.scatter(y_true_original, best['y_pred'], alpha=0.5, color='orange')
plt.plot([y_true_original.min(), y_true_original.max()],
         [y_true_original.min(), y_true_original.max()], 'r--')
plt.xlabel('Valores reales')
plt.ylabel('Valores predichos')
plt.title(f"Predicción: {best['model']}")
plt.grid(True)
plt.tight_layout()
plt.show()

# Pérdida entrenamiento (Red Neuronal)
plt.figure()
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.xlabel("Épocas")
plt.ylabel("Pérdida")
plt.title("Pérdida durante entrenamiento (NN)")
plt.legend()
plt.show()

