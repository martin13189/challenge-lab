import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mantenimiento Predictivo", page_icon="🏭", layout="wide")

FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
ESTADOS = {0: "Operación Normal", 1: "Mantenimiento Preventivo", 2: "Fallo Crítico"}


@st.cache_resource
def cargar_modelo():
    # Depende solo del .pkl (no del CSV)
    return joblib.load("modelo_mantenimiento.pkl")


modelo = cargar_modelo()

st.title("🏭 Sistema Híbrido de Mantenimiento Predictivo")
st.caption("ML (Random Forest) + IA Generativa (Groq) para órdenes de trabajo")

# ---------- Sidebar ----------
st.sidebar.header("🎛️ Lecturas de sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 120.0, 60.0, 0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, 0.1)
horas = st.sidebar.slider("Horas de operación", 0, 5000, 300, 10)
presion = st.sidebar.slider("Presión (PSI)", 70.0, 170.0, 92.0, 0.5)

# ---------- Métricas ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

# ---------- Predicción ----------
entrada = pd.DataFrame([[temperatura, vibracion, horas, presion]], columns=FEATURES)
estado = int(modelo.predict(entrada)[0])
probas = modelo.predict_proba(entrada)[0]
prob_estado = float(probas[list(modelo.classes_).index(estado)])

st.divider()
st.subheader("🔍 Diagnóstico del modelo ML")
if estado == 0:
    st.success(f"✅ {ESTADOS[0]} — Probabilidad: {prob_estado * 100:.1f}%")
elif estado == 1:
    st.warning(f"⚠️ {ESTADOS[1]} — Probabilidad: {prob_estado * 100:.1f}%")
else:
    st.error(f"🚨 {ESTADOS[2]} — Probabilidad: {prob_estado * 100:.1f}%")

with st.expander("Ver probabilidades por clase"):
    for clase, p in zip(modelo.classes_, probas):
        st.write(f"**{ESTADOS[int(clase)]}**: {p * 100:.1f}%")
        st.progress(float(p))

# ---------- Groq ----------
st.divider()
st.subheader("📋 Orden de Trabajo (IA Generativa)")

SYSTEM_PROMPT = (
    "Eres un Jefe de Mantenimiento Industrial con 20 años de experiencia en plantas "
    "de manufactura automatizada. Respondes en español, de forma técnica, clara y concisa."
)


def construir_prompt(estado, t, v, h, p):
    datos = f"Temperatura: {t} °C, Vibración: {v} mm/s, Horas de operación: {h}, Presión: {p} PSI."
    if estado == 0:
        return (
            f"Lecturas: {datos}\nEl modelo clasificó la máquina como OPERACIÓN NORMAL. "
            "Emite un dictamen BREVE (máximo 3 líneas) de monitoreo preventivo de rutina."
        )
    nivel = "MANTENIMIENTO PREVENTIVO" if estado == 1 else "FALLO CRÍTICO (paro inmediato)"
    return (
        f"Lecturas: {datos}\nEl modelo clasificó la máquina en estado: {nivel}.\n"
        "Genera una ORDEN DE TRABAJO en formato Markdown con exactamente estas secciones:\n"
        "1. **Folio** (formato OT-AAAA-XXXX)\n"
        "2. **Diagnóstico**\n"
        "3. **Acciones Técnicas** (exactamente 3, numeradas)\n"
        "4. **Equipo de Seguridad (EPP)**\n"
        + ("Incluye el protocolo de paro inmediato y marca la prioridad como URGENTE." if estado == 2
           else "Indica prioridad media y ventana de programación.")
    )


def generar_orden(api_key):
    from groq import Groq

    client = Groq(api_key=api_key)
    modelos_activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
    ]
    modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])
    resp = client.chat.completions.create(
        model=modelo_groq,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": construir_prompt(estado, temperatura, vibracion, horas, presion)},
        ],
        temperature=0.3,
    )
    return modelo_groq, resp.choices[0].message.content


try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = None
    st.info("🔑 No se encontró `GROQ_API_KEY` en `st.secrets`. Se muestra solo el diagnóstico de ML.")

if api_key:
    try:
        with st.spinner("Generando con Groq..."):
            modelo_usado, texto = generar_orden(api_key)
        st.caption(f"Modelo Groq utilizado: `{modelo_usado}`")
        st.markdown(texto)
    except Exception as e:
        st.warning(
            "⚠️ No se pudo contactar a Groq (clave inválida o límite de peticiones). "
            "El diagnóstico de ML sigue disponible arriba."
        )
        st.caption(f"Detalle técnico: {type(e).__name__}")
