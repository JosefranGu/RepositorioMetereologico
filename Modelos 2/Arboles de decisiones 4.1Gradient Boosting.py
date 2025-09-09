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

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_auc_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

import warnings
warnings.filterwarnings('ignore')

# 1. Carga y limpieza de datos
clima = pd.read_csv("dataset2020-2025actuliazando.csv")

# Limpiar nombres de columnas
clima.columns = clima.columns.str.strip()
clima.columns = clima.columns.str.replace(r'[\[\]<>]', '', regex=True)  # Quitar caracteres conflictivos

# Eliminar columna timestamp si existe
if 'timestamp' in clima.columns:
    clima = clima.drop(columns=['timestamp'])

# Eliminar filas con valores nulos
clima = clima.dropna()

# 2. Crear etiqueta binaria
median_val = clima['Radiation Direct Shortwave Radiation'].median()
clima['temp_class'] = (clima['Radiation Direct Shortwave Radiation'] > median_val).astype(int)

# 3. Definir variables predictoras y target
variables = [
    'Radiation Diffuse Shortwave Radiation',
    'Cloud Cover High high cld lay',
    'Temperature 850mb'
]
X = clima[variables]
y = clima['temp_class']

# 4. División de datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Definir modelos
models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    'LightGBM': LGBMClassifier(random_state=42),
    'CatBoost': CatBoostClassifier(verbose=0, random_state=42)
}

results = {}

# 6. Entrenamiento y evaluación
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = None
    if hasattr(model, 'predict_proba'):
        try:
            roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except:
            pass
    results[name] = {
        'accuracy': acc,
        'report': report,
        'cm': cm,
        'roc_auc': roc_auc
    }
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    if roc_auc is not None:
        print(f"ROC AUC: {roc_auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Baja', 'Alta']))

# 7. Identificar el mejor modelo por accuracy
best_model = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
print(f"\nModelo con mejor accuracy: {best_model}")

# 8. Visualizar árbol si corresponde
if best_model == 'Decision Tree':
    plt.figure(figsize=(12, 8))
    plot_tree(models['Decision Tree'], feature_names=variables, class_names=['Baja', 'Alta'], filled=True)
    plt.title("Árbol de Decisión - Clasificación")
    plt.show()

# 9. Mostrar matriz de confusión del mejor modelo
best_cm = results[best_model]['cm']
disp = ConfusionMatrixDisplay(confusion_matrix=best_cm, display_labels=['Baja', 'Alta'])
disp.plot(cmap='Blues', values_format='d')
plt.title(f"Matriz de Confusión - {best_model}")
plt.show()

# 10. Predicción con nuevos datos
nuevos = pd.DataFrame([[5, 10, 10]], columns=variables)
pred_label = models[best_model].predict(nuevos)[0]
etiqueta = "Alta radiación solar directa" if pred_label == 1 else "Baja radiación solar directa"
print("\nPredicción para nuevos datos:", etiqueta)

