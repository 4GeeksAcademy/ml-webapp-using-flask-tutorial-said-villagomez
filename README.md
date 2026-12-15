# Riesgo de impago de tarjeta de crédito — App web con Flask

App web que estima el riesgo de que un cliente de tarjeta de crédito caiga en impago el próximo mes, a partir de 8 variables de su perfil e historial de pagos.

## 🔗 App en vivo

**https://credit-default-flask-said.onrender.com**

> Está en el plan gratuito de Render: si lleva un rato sin uso, la primera carga puede tardar ~50 segundos.

## Cómo funciona

- **Datos:** UCI *Default of Credit Card Clients* (30,000 clientes de Taiwán, 23 variables, objetivo: impago el mes siguiente).
- **Modelo:** `HistGradientBoostingClassifier` con `class_weight="balanced"`, optimizado con `RandomizedSearchCV` (ROC-AUC de prueba: 0.764 con 8 variables).
- **Variables del formulario:** límite de crédito, edad, estudios, estatus de pago de los últimos 3 meses, saldo del último estado de cuenta y último pago.
- **Resultado:** un *puntaje de riesgo* (no es una probabilidad real por el balanceo de clases) con bandas: bajo < 0.40, medio 0.40–0.60, alto ≥ 0.60.
- Se excluyeron SEXO y ESTADO CIVIL por ser atributos sensibles en decisiones de crédito.

## Estructura

- `src/credit_default_model.ipynb` — exploración, comparación de modelos, optimización y guardado del modelo.
- `src/app.py` — aplicación Flask.
- `src/templates/index.html` — formulario web.
- `models/hgb_credit_default_8vars_balanced_42.sav` — modelo entrenado.

## Ejecutar en local

    pip install -r requirements.txt
    gunicorn --chdir src app:app

## Recursos externos utilizados

- Dataset: [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- [Flask](https://flask.palletsprojects.com/) y [scikit-learn](https://scikit-learn.org/)
- Despliegue: [Render](https://render.com/)
- Lecciones de 4Geeks Academy sobre Flask y despliegue

*Proyecto educativo: no debe usarse para decisiones reales de crédito.*