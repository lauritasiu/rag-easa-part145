"""Interfaz web del asistente Part-145. Se arranca con: python3 -m streamlit run app.py"""
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

from buscar import armar_contexto, cargar_fichas
from responder import INSTRUCCIONES, preguntar_llm


st.set_page_config(page_title="Asistente Part-145", page_icon="✈️")


@st.cache_resource(show_spinner="Preparando las fichas (solo la primera vez)...")
def preparar():
    fichas = cargar_fichas()
    modelo = SentenceTransformer("intfloat/multilingual-e5-small")
    vectores = modelo.encode(
        [f"passage: {f['titulo']}\n{f['texto']}" for f in fichas],
        normalize_embeddings=True)
    return fichas, modelo, vectores


st.markdown("""
<style>
.block-container {max-width: 820px; padding-top: 3rem;}
.cabecera {background: linear-gradient(120deg, #0b2545, #1e6091); color: white;
           padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}
.cabecera h1 {color: white; font-size: 1.8rem; margin: 0; padding: 0;}
.cabecera p {margin: .4rem 0 0; opacity: .85;}
</style>
<div class="cabecera">
  <h1>✈️ Asistente EASA Part-145</h1>
  <p>Pregunta sobre la normativa de mantenimiento y comprueba la fuente.</p>
</div>
""", unsafe_allow_html=True)

EJEMPLOS = [
    "¿Qué edad mínima debe tener un certificador?",
    "¿Cuánto tiempo se guardan los registros de mantenimiento?",
    "¿Qué hay que comprobar al terminar un trabajo?",
]


def usar_ejemplo(texto):
    st.session_state["pregunta"] = texto


with st.sidebar:
    st.header("Prueba con un ejemplo")
    for ejemplo in EJEMPLOS:
        st.button(ejemplo, on_click=usar_ejemplo, args=(ejemplo,))
    st.divider()
    st.warning("Proyecto de aprendizaje. No usar para decisiones de mantenimiento: "
               "comprueba siempre la fuente oficial.")

np.seterr(divide="ignore", over="ignore", invalid="ignore")
fichas, modelo, vectores = preparar()

with st.form("consulta"):
    pregunta = st.text_input("Tu pregunta", key="pregunta", placeholder="Escribe aquí tu duda")
    enviar = st.form_submit_button("Preguntar", type="primary")

if enviar and pregunta.strip():
    try:
        with st.spinner("Buscando y redactando..."):
            en = preguntar_llm([{"role": "user", "content":
                "Translate into English. Reply only with the translation.\n\n" + pregunta}])
            q_es, q_en = modelo.encode(
                [f"query: {pregunta}", f"query: {en}"], normalize_embeddings=True)
            orden = (vectores @ q_es + vectores @ q_en).argsort()[::-1][:5]
            mejores = [fichas[i] for i in orden]
            respuesta = preguntar_llm([
                {"role": "system", "content": INSTRUCCIONES},
                {"role": "user", "content":
                    f"Fragmentos:\n{armar_contexto(mejores)}\n\nPregunta: {pregunta}"},
            ])
    except ConnectionError:
        st.error("No puedo conectar con Ollama. Ábrelo y vuelve a intentarlo.")
        st.stop()

    st.subheader("Respuesta")
    with st.container(border=True):
        st.markdown(respuesta)

    st.subheader("Fuentes consultadas")
    etiquetas = {"norma": "🔵 Norma", "AMC": "🟢 AMC", "GM": "🟡 Guía (GM)", "apéndice": "⚪ Apéndice"}
    for f in mejores:
        with st.expander(f"{etiquetas.get(f['tipo'], f['tipo'])} · {f['titulo']} · pág. {f['pagina']}"):
            st.text(f["texto"])