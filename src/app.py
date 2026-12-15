# ---------------------------------------------------------------
# App web en Flask: riesgo de impago de tarjeta de crédito
# Modelo: HistGradientBoostingClassifier (8 variables, class_weight="balanced")
# ---------------------------------------------------------------
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Ruta RELATIVA a este archivo (no absoluta): funciona igual en Codespace, en tu PC y en Render
RUTA_MODELO = Path(__file__).resolve().parent.parent / "models" / "hgb_credit_default_8vars_balanced_42.sav"

# Se carga UNA sola vez al arrancar el servidor (no en cada petición)
with open(RUTA_MODELO, "rb") as f:
    modelo = pickle.load(f)

# Orden exacto de columnas con el que se entrenó el modelo
COLUMNAS = list(modelo.feature_names_in_)


def clasificar_riesgo(puntaje):
    """Convierte el puntaje del modelo en una banda de riesgo."""
    if puntaje < 0.40:
        return "Bajo", "bajo"
    if puntaje < 0.60:
        return "Medio", "medio"
    return "Alto", "alto"


@app.route("/", methods=["GET", "POST"])
def index():
    resultado = None
    error = None
    valores = {}

    if request.method == "POST":
        try:
            # 1) Leer y convertir lo que escribió el usuario (llega como texto)
            valores = {
                "LIMIT_BAL": float(request.form["LIMIT_BAL"]),
                "AGE": float(request.form["AGE"]),
                "EDUCATION": float(request.form["EDUCATION"]),
                "PAY_0": float(request.form["PAY_0"]),
                "PAY_2": float(request.form["PAY_2"]),
                "PAY_3": float(request.form["PAY_3"]),
                "BILL_AMT1": float(request.form["BILL_AMT1"]),
                "PAY_AMT1": float(request.form["PAY_AMT1"]),
            }

            # 2) Validaciones básicas de negocio
            if valores["LIMIT_BAL"] <= 0:
                raise ValueError("El límite de crédito debe ser mayor a 0.")
            if not 18 <= valores["AGE"] <= 100:
                raise ValueError("La edad debe estar entre 18 y 100 años.")

            # 3) DataFrame de una fila, con las columnas en el orden del entrenamiento
            X = pd.DataFrame([valores])[COLUMNAS]

            # 4) Puntaje de riesgo (no es una probabilidad real por el balanceo de clases)
            puntaje = float(modelo.predict_proba(X)[0, 1])
            banda, clase = clasificar_riesgo(puntaje)
            resultado = {"puntaje": round(puntaje, 3), "banda": banda, "clase": clase}

        except (KeyError, ValueError) as e:
            error = str(e) if str(e) and "could not convert" not in str(e) else "Revisa que todos los campos sean números válidos."

    return render_template("index.html", resultado=resultado, error=error, valores=valores)


if __name__ == "__main__":
    # Solo para pruebas locales; en Render lo arranca gunicorn
    app.run(host="0.0.0.0", port=5000, debug=True)
