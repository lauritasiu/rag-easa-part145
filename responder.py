"""Responder a una pregunta usando las fichas encontradas."""
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from buscar import cargar_fichas, armar_contexto

LLM = "qwen3.5:9b"
INSTRUCCIONES = """Eres un asistente sobre la normativa EASA Part-145.
Responde en español usando SOLO los fragmentos proporcionados.
Cita el artículo y la página de cada afirmación.
Distingue la norma (obligatoria) de los AMC y GM (cumplimiento y orientación).
Si la respuesta no está en los fragmentos, di que no la has encontrado.
Responde de forma breve y directa.
Menciona los AMC o GM solo si aportan información a la respuesta.
Traduce "certificate of release to service" como "certificado de aptitud para el servicio (CRS)".
Incluye todas las obligaciones que respondan a la pregunta.
Antes de usar un fragmento, comprueba a quién se aplica. No presentes como regla general una condición prevista para un caso particular.
No añadas notas ni temas relacionados que no se han preguntado."""


def preguntar_llm(mensajes):
    respuesta = ollama.chat(model=LLM, messages=mensajes, think=False,
                            options={"temperature": 0, "num_ctx": 12288})
    return respuesta["message"]["content"].strip()


def main():
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    fichas = cargar_fichas()
    modelo = SentenceTransformer("intfloat/multilingual-e5-small")
    vectores = modelo.encode(
        [f"passage: {f['titulo']}\n{f['texto']}" for f in fichas],
        normalize_embeddings=True, show_progress_bar=True)

    while pregunta := input("\nPregunta (Enter para salir): ").strip():
        pregunta_en = preguntar_llm([{"role": "user", "content":
            "Translate into English. Reply only with the translation.\n\n" + pregunta}])
        print(f"  [traducción] {pregunta_en}")

        q_es, q_en = modelo.encode(
            [f"query: {pregunta}", f"query: {pregunta_en}"], normalize_embeddings=True)
        notas = vectores @ q_es + vectores @ q_en
        mejores = [fichas[i] for i in notas.argsort()[::-1][:5]]
        contexto = armar_contexto(mejores)
        for f in mejores:
            print(f"  [usada] {f['titulo']} (pág. {f['pagina']}) {f['texto'][:60]!r}")

        print("\n" + preguntar_llm([
            {"role": "system", "content": INSTRUCCIONES},
            {"role": "user", "content": f"Fragmentos:\n{contexto}\n\nPregunta: {pregunta}"},
        ]))


if __name__ == "__main__":
    main()