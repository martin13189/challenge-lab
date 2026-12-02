import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]

# 1. Cargar y limpiar
df = pd.read_csv("sensores_planta.csv").dropna()
print(f"Registros cargados: {len(df)}")

X = df[FEATURES]
y = df["estado"]

# 2. Division 80/20 (estratificada para conservar las 3 clases en prueba)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Entrenamiento
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 4. Evaluacion
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
if precision < 0.80:
    print("⚠️ La precisión es menor a 80%. Revisa el dataset.")

# 5. Exportar
joblib.dump(modelo, "modelo_mantenimiento.pkl")
print("✅ Modelo exportado como modelo_mantenimiento.pkl")
