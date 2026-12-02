import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Predictor Académico UAP", page_icon="📊", layout="wide")

st.title("📊 Predictor de Rendimiento y Comportamiento Académico")
st.markdown("### Proyecto 3 - Métodos Estadísticos (Ridge Regression & Random Forest)")
st.markdown("---")


def limpiar_texto(valor):
    if pd.isna(valor):
        return ""
    return " ".join(str(valor).replace("\xa0", " ").replace("\n", " ").split()).strip()


@st.cache_data
def cargar_datos():
    df = pd.read_excel("datos_estudiantes.xlsx", sheet_name="Sheet1")
    df.columns = [limpiar_texto(c) for c in df.columns]
    return df


try:
    df = cargar_datos()

    # Mapeo de columnas de hábitos y calificaciones del Excel
    col_last_grade = "What was your grade the last period? (Specify) Example: 6.7"
    col_current_grade = "What is your grade in the current period? (Approximately)"
    col_study_hours = "How many hours do you study outside class?"
    col_employed = "Are you currently employed while studying?"
    col_work_hours = "How many hours do you work per day?"
    col_sleep_hours = "How many hours do you sleep per night?"
    col_attendance = "How many days per week do you usually attend classes?"
    col_assignments = "How often do you complete your assignments on time?"
    col_social_media = "How many hours per day do you spend on social media or entertainment?"
    col_stress = "How would you rate your stress level during midterm exams?"
    col_distracted = "How often do you feel distracted while studying?"
    col_study_place = "Where do you usually study?"

    # Convertir variables de comportamiento a valores numéricos ordenados
    mapa_estudio = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6 or more": 6}
    mapa_si_no = {"No": 0, "Yes": 1}
    mapa_asistencia = {
        "2 days": 2,
        "3 days": 3,
        "4 days": 4,
        "5 days": 5,
        "6 days": 6,
    }
    mapa_frecuencia = {"Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4}
    mapa_lugar = {
        "Other": 0,
        "At home": 1,
        "At the university": 2,
        "At a library": 3,
    }

    data = pd.DataFrame(index=df.index)
    data["Horas de estudio fuera de clase"] = (
        df[col_study_hours].apply(limpiar_texto).map(mapa_estudio)
    )
    data["Trabaja actualmente (0=No, 1=Sí)"] = (
        df[col_employed].apply(limpiar_texto).map(mapa_si_no)
    )
    data["Horas de trabajo por día"] = pd.to_numeric(df[col_work_hours], errors="coerce")
    data["Horas de sueño por noche"] = pd.to_numeric(df[col_sleep_hours], errors="coerce")
    data["Días de asistencia a clase por semana"] = (
        df[col_attendance].apply(limpiar_texto).map(mapa_asistencia)
    )
    data["Puntualidad en tareas (1=Rarely a 4=Always)"] = (
        df[col_assignments].apply(limpiar_texto).map(mapa_frecuencia)
    )
    data["Horas en redes sociales o entretenimiento"] = pd.to_numeric(
        df[col_social_media], errors="coerce"
    )
    data["Nivel de estrés en parciales (0-10)"] = pd.to_numeric(
        df[col_stress], errors="coerce"
    )
    data["Frecuencia de distracción al estudiar (1-4)"] = (
        df[col_distracted].apply(limpiar_texto).map(mapa_frecuencia)
    )
    data["Lugar habitual de estudio (0-3)"] = (
        df[col_study_place].apply(limpiar_texto).map(mapa_lugar)
    )
    data["Calificación periodo actual"] = pd.to_numeric(
        df[col_current_grade], errors="coerce"
    )
    data["Calificación periodo anterior"] = pd.to_numeric(
        df[col_last_grade], errors="coerce"
    )

    # Rellenar faltantes en variables predictoras con la mediana y quitar filas sin variable objetivo
    for col in data.columns:
        if col != "Calificación periodo anterior":
            data[col] = data[col].fillna(data[col].median())

    data = data.dropna(subset=["Calificación periodo anterior"]).copy()

    st.caption(f"Encuestas cargadas en el Excel: **{len(df)}** | Registros válidos para modelar: **{len(data)}**")

    X = data.drop(columns=["Calificación periodo anterior"])
    Y = data["Calificación periodo anterior"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    col_izq, col_der = st.columns([1.3, 1], gap="large")

    with col_izq:
        st.subheader("🎛️ Simulador de Comportamientos y Hábitos")
        st.write("Ajusta los controles para simular distintos comportamientos y predecir el resultado:")

        valores_usuario = []
        for col in X.columns:
            val_min = float(X[col].min())
            val_max = float(X[col].max())
            val_med = float(X[col].median())

            if val_min == val_max:
                val_max = val_min + 1.0

            # Usar paso entero cuando los valores originales son enteros
            es_entero = float(X[col].dropna().apply(float.is_integer).all())
            if es_entero:
                val = st.slider(
                    f"**{col}**",
                    min_value=int(val_min),
                    max_value=int(val_max),
                    value=int(round(val_med)),
                    step=1,
                )
            else:
                val = st.slider(
                    f"**{col}**",
                    min_value=val_min,
                    max_value=val_max,
                    value=val_med,
                )
            valores_usuario.append(float(val))

    with col_der:
        st.subheader("📈 Rendimiento de los Modelos")

        m1, m2 = st.columns(2)
        m1.metric("Ridge R²", f"{r2_score(y_test, ridge_pred):.2f}")
        m2.metric("Random Forest R²", f"{r2_score(y_test, rf_pred):.2f}")

        e1, e2 = st.columns(2)
        e1.metric("Ridge MSE", f"{mean_squared_error(y_test, ridge_pred):.2f}")
        e2.metric("Random Forest MSE", f"{mean_squared_error(y_test, rf_pred):.2f}")

        st.markdown("---")
        st.subheader("🎯 Predicción del Comportamiento / Resultado")

        if st.button("🚀 Predecir Resultado", use_container_width=True):
            entrada = np.array([valores_usuario])
            res_ridge = float(ridge.predict(entrada)[0])
            res_rf = float(rf.predict(entrada)[0])

            res_c1, res_c2 = st.columns(2)
            res_c1.metric("Modelo Ridge", f"{res_ridge:.2f}")
            res_c2.metric("Random Forest", f"{res_rf:.2f}")

            st.success("¡Predicción calculada con éxito usando las 103 encuestas!")

except Exception as e:
    st.error(f"Ocurrió un error al procesar los datos: {e}")