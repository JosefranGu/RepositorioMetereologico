import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# 1. Cargar datos
file_path = "dataset2020-2025actuliazando.csv"
df = pd.read_csv(file_path)

# 2. Limpiar columnas (espacios) y eliminar 'timestamp'
df.columns = df.columns.str.strip()
df = df.drop(columns=['timestamp'])

# 3. Eliminar filas con valores nulos
df = df.dropna()

# 4. Filtrar valores positivos en las variables que usarás
variables = [
    'Cloud CAPE [180-0 mb above gnd]',
    'Temperature [700mb]',
    'Wind Speed [500 mb]',
    'Wind Speed [10m]',
    'Wind Speed [100m]',
    'Precipitation Relative Humidity [2m]',  
    'Cloud Cover Total'
]
variables_y = 'Wind Gust'

# Filtrar para que todas esas variables sean > 0
df = df[(df[variables + [variables_y]] > 0).all(axis=1)].reset_index(drop=True)

# 5. Seleccionar X e Y y aplicar log1p (logaritmo para variables con cero o valores pequeños)
X_new = np.log1p(df[variables])
Y_log = np.log1p(df[variables_y])

# 6. Dividir en entrenamiento y prueba (80%-20%)
X_train, X_test, Y_train, Y_test = train_test_split(X_new, Y_log, test_size=0.2, random_state=42)

# 7. Crear pipeline con polinomios grado 2 y regresión lineal
model_poly = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())

# 8. Entrenar modelo
model_poly.fit(X_train, Y_train)

# 9. Predecir con el conjunto de prueba
Y_pred = model_poly.predict(X_test)

# 10. Evaluar resultados
mae = mean_absolute_error(Y_test, Y_pred)
mse = mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print(f"Error Absoluto Medio (MAE) con polinomios: {mae:.4f}")
print(f"Error Cuadrático Medio (MSE) con polinomios: {mse:.4f}")
print(f"Coeficiente de Determinación (R²) con polinomios: {r2:.4f}")

# 11. Graficar valores reales vs predichos
plt.figure(figsize=(8,6))
plt.scatter(Y_test, Y_pred, alpha=0.5, label='Predicciones')
plt.plot(Y_test, Y_test, 'r--', label='Línea ideal (y=x)')
plt.xlabel("Valores Reales (log1p)")
plt.ylabel("Valores Predichos (log1p)")
plt.title("Regresión Lineal Polinomial: Valores Reales vs Predichos")
plt.legend()
plt.grid()
plt.show()

# 12. Histograma de residuos
residuos = Y_test - Y_pred
plt.figure(figsize=(8,6))
sns.histplot(residuos, bins=30, kde=True, color="purple")
plt.axvline(0, color='red', linestyle='dashed')
plt.title("Distribución de Residuos")
plt.xlabel("Error (Residuo)")
plt.ylabel("Frecuencia")
plt.grid()
plt.show()

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_train)
feature_names = poly.get_feature_names_out(variables)

model = LinearRegression()
model.fit(X_poly, Y_train)

for name, coef in zip(feature_names, model.coef_):
    print(f"{name}: {coef:.4f}")
