import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error


# 1. Cargar los datos desde el CSV
file_path = "dataset2020-2025actuliazando.csv"
df = pd.read_csv(file_path)

# 2. Eliminar espacios en los nombres de las columnas
df.columns = df.columns.str.strip()

# 3. Eliminar la columna 'timestamp'
df = df.drop(columns=['timestamp'])

# 4. Eliminar todas las filas con valores nulos
df = df.dropna()



# Mostrar cuántas filas hay antes del filtro de ceros
print(f"Filas antes del filtro de ceros: {df.shape[0]}")


# Variables de interés
variables_filtrar = ['Temperature [2m]', 'Precipitation Total', 'Cloud Cover Total']

# Filtrar filas donde ninguna de las columnas seleccionadas tenga un valor igual a 0
df = df[(df[variables_filtrar] != 0).all(axis=1)]

# Eliminar columnas con valores nulos (opcional pero recomendable para evitar errores)
df = df.dropna(axis=1)

# Definir características (X) y variable objetivo (y)
X = df[variables_filtrar]
y = df['Cloud Cover Total']

# Dividir el conjunto de datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Escalar características
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Inicializar y entrenar el modelo Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=0)
rf.fit(X_train_scaled, y_train)

# Realizar predicciones
y_pred = rf.predict(X_test_scaled)

# Evaluar el modelo
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"Error absoluto medio (MAE): {mae:.4f}")
print(f"Error cuadrático medio (MSE): {mse:.4f}")
print(f"Coeficiente de determinación (R²): {r2:.4f}")

# Visualización: comparación entre valores reales y predichos
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # línea de referencia
plt.xlabel('Valores reales')
plt.ylabel('Valores predichos')
plt.title('Random Forest: Valores reales vs. predichos')
plt.grid(True)
plt.tight_layout()
plt.show()

mae = mean_absolute_error(y_test, y_pred)
print(mae)
