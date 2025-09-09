"""
Por qué destaca: La radiación directa de onda corta es importante para estimar la energía solar
que llega directamente a la superficie. 
Aquí estamos considerando la radiación difusa,
la cobertura nubosa alta y la temperatura en niveles
medios de la atmósfera para hacer esta predicción.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error

# Cargar el dataset
clima = pd.read_csv("dataset2020-2025actuliazando.csv")  # Asegúrate de que el archivo esté en la ruta correcta

# 2. Eliminar espacios en los nombres de las columnas
clima.columns = clima.columns.str.strip()

# 3. Eliminar la columna 'timestamp' (si no es relevante para el análisis)
if 'timestamp' in clima.columns:
    clima = clima.drop(columns=['timestamp'])

# 4. Eliminar todas las filas con valores nulos
clima = clima.dropna()

# Crear una variable binaria para la clasificación (por ejemplo, temperatura por encima o por debajo de un umbral)
clima['temp_class'] = (clima['Radiation Direct Shortwave Radiation'] > clima['Radiation Direct Shortwave Radiation'].median()).astype(int)

# Resumen del dataset
print("Resumen de datos:")
print(clima.info())
print("Mostrar las primeras filas:")
print(clima.head())

# Variables independientes
variables = ['Radiation Diffuse Shortwave Radiation', 'Cloud Cover High [high cld lay]', 'Temperature [850mb]']

# Datos de entrenamiento y prueba
X = clima[variables]  # Variables independientes
y = clima['temp_class']  # Variable dependiente (ahora 'temp_class' es nuestra variable objetivo binaria)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Crear y entrenar el modelo de clasificación
tree_classifier = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_classifier.fit(X_train, y_train)

# Predicciones
y_pred = tree_classifier.predict(X_test)

# Evaluación del modelo
print("Reporte de Clasificación")
print(classification_report(y_test, y_pred))
print("Matriz de Confusión")
print(confusion_matrix(y_test, y_pred))

# Mostrar el árbol de decisión
plt.figure(figsize=(12,8))
plot_tree(tree_classifier, feature_names=variables, class_names=['Baja radiación solar directa de onda corta', 'Alta radiación solar directa de onda corta'], filled=True)
plt.title("Árbol de Decisión - Clasificación de radiación solar directa de onda corta")
plt.show()

# Clasificación de nuevos datos (Ejemplo de predicción para nuevos valores de las variables)
nuevos_datos = pd.DataFrame([[5, 10, 10]], columns=variables)

# Realizar la predicción
nueva_prediccion = tree_classifier.predict(nuevos_datos)
print("Predicción", "Alta radiación solar directa de onda corta" if nueva_prediccion[0] == 1 else "Baja radiación solar directa de onda corta")

# Evaluación del modelo
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Baja radiación solar directa de onda corta", "Alta radiación solar directa de onda corta"])
disp.plot(cmap='Blues', values_format='d')
plt.title("Matriz de Confusión")
plt.show()


# Evaluar el modelo
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"Error absoluto medio (MAE): {mae:.4f}")
print(f"Error cuadrático medio (MSE): {mse:.4f}")
print(f"Coeficiente de determinación (R²): {r2:.4f}")
