#La cantidad de radiación solar de onda corta en la superficie.
#¿Para qué sirve?
#Este tipo de modelo es útil para predecir la cantidad de radiación solar recibida, que es importante para:
#Estudios climáticos y meteorológicos.
#Energías renovables, por ejemplo, para estimar la generación potencial de paneles solares.
#Modelos de pronóstico meteorológicos

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error
import shap
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input,Dropout
from tensorflow.keras.optimizers import Adam 


# ============================================
# 📁 Cargar el dataset
# ============================================
csv_path = 'dataset2020-2025actuliazando.csv'
df = pd.read_csv(csv_path)
print(df.head())
df.columns = df.columns.str.strip()

df = df.drop(columns=['timestamp'], errors='ignore')
df = df.dropna()

df = df[(df[['Temperature [2m]',
             'Temperature [900mb]',
             'Precipitation Relative Humidity [2m]',
             'Cloud Cover Total',
             'Cloud Cover Low [low cld lay]',
             'Cloud CAPE [180-0 mb above gnd]',
             'Wind Speed [10m]',
             'Wind Speed [500 mb]',
             'Radiation Diffuse Shortwave Radiation',
             'Radiation Direct Shortwave Radiation',
             'Radiation Sunshine Duration',
             'Radiation Shortwave Radiation']] > 0).all(axis=1)]
df = df.reset_index(drop=True)
print(f"✅ Filas después de limpieza: {df.shape[0]}")

# ============================================
# 📊 Preparar variables
# ============================================
variables_filtrar = ['Temperature [2m]',
             'Temperature [900mb]',
             'Precipitation Relative Humidity [2m]',
             'Cloud Cover Total',
             'Cloud Cover Low [low cld lay]',
             'Cloud CAPE [180-0 mb above gnd]',
             'Wind Speed [10m]',
             'Wind Speed [500 mb]',
             'Radiation Diffuse Shortwave Radiation',
             'Radiation Direct Shortwave Radiation',
             'Radiation Sunshine Duration']
X = np.log1p(df[variables_filtrar])
Y = np.log1p(df['Radiation Shortwave Radiation'])

XY = pd.concat([X, Y], axis=1).dropna()
X = XY[variables_filtrar]
Y = XY['Radiation Shortwave Radiation']

# ============================================
# 🔄 Entrenamiento
# ============================================
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.25, random_state=0)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ✅ Red Neuronal con Input(shape=...)
model = Sequential()
model.add(Input(shape=(X_train.shape[1],)))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(1))  # ✅ Capa de salida corregida

model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
history = model.fit(X_train_scaled, y_train, epochs=300, batch_size=64,validation_data=(X_test_scaled, y_test), verbose=0)

# ============================================
# 📈 Evaluación
# ============================================
y_pred_nn = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred_nn)
r2 = r2_score(y_test, y_pred_nn)
mae = mean_absolute_error(y_test, y_pred_nn)
print(f"Error absoluto medio (MAE): {mae:.4f}")
print(f"✅ MSE: {mse:.2f}")
print(f"✅ R²: {r2:.2f}")


#Inversion del resultado
# Invertir log1p
y_test_original = np.expm1(y_test)
y_pred_original = np.expm1(y_pred_nn)

print("MAE (original):", mean_absolute_error(y_test_original, y_pred_original))
print("MSE (original):", mean_squared_error(y_test_original, y_pred_original))
print("R² (original):", r2_score(y_test_original, y_pred_original))


plt.figure()
plt.scatter(y_test, y_pred_nn, alpha=0.5)
plt.xlabel("Valores reales")
plt.ylabel("Valores predichos")
plt.title("Predicciones Red Neuronal")
plt.show()

plt.figure()
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.xlabel("Épocas")
plt.ylabel("Pérdida")
plt.title("Pérdida durante entrenamiento")
plt.legend()
plt.show()

# ============================================
# 💡 SHAP - Interpretabilidad
# ============================================
#X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
#X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns)

#explainer = shap.Explainer(model, X_train_df)
#shap_values = explainer(X_test_df)

#shap.summary_plot(shap_values, X_test_df)

#shap_importance = pd.DataFrame({
#    'Variable': variables_filtrar,
#    'Importancia': np.abs(shap_values.values).mean(axis=0)
#}).sort_values(by='Importancia', ascending=False)

#print("\n📌 Importancia de las variables según SHAP:")
#print(shap_importance)
