import streamlit as st
import joblib
import re
from pathlib import Path

st.set_page_config(
    page_title="Analizador de Sentimientos",
    page_icon="🤖"
)

@st.cache_resource
def cargar_modelo():
    ruta = Path(__file__).parent / "modelo_sentimientos.joblib"
    return joblib.load(ruta)

modelo = cargar_modelo()

st.title("🤖 Analizador de Sentimientos")
st.caption("Computación en la Nube | UTH")
st.write("Desarrollado por Julio Serrano")
st.write("Analiza opiniones de clientes mediante inteligencia artificial.")

texto = st.text_area(
    "Escribe una reseña en inglés:",
    height=150
)

if st.button("Analizar Sentimiento", type="primary"):
    limpio = texto.lower()
    limpio = re.sub(r"<[^>]+>", " ", limpio)
    limpio = re.sub(r"[^a-z\s]", " ", limpio)
    limpio = re.sub(r"\s+", " ", limpio).strip()

    if limpio:
        resultado = modelo.predict([limpio])[0]
        confianza = max(modelo.predict_proba([limpio])[0])

        if resultado == "Positivo":
            st.success("🟢 Sentimiento positivo")
        elif resultado == "Negativo":
            st.error("🔴 Sentimiento negativo")
        else:
            st.warning("🟡 Sentimiento neutral")

        st.metric("Confianza del modelo", f"{confianza:.2%}")
        st.progress(float(confianza))
    else:
        st.warning("Ingresa una reseña válida.")
