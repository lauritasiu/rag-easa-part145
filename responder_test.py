"""Responde las 20 preguntas del examen y guarda todo en respuestas.txt."""
import numpy as np

from buscar import CARPETA, armar_contexto, cargar_fichas
from evaluar_test import PREGUNTAS
from responder import INSTRUCCIONES, preguntar_llm


def main():
    from sentence_transformers import SentenceTransformer

    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    fichas = cargar_fichas()
    modelo = SentenceTransformer("intfloat/multilingual-e5-small")
    vectores = modelo.encode(
        [f"passage: {f['titulo']}\n{f['texto']}" for f in fichas],
        normalize_embeddings=True, show_progress_bar=True)

    with open(CARPETA / "respuestas.txt", "w", encoding="utf-8") as salida:
        def escribir(texto):
            print(texto)
            salida.write(texto + "\n")
            salida.flush()  # así no se pierde lo hecho si se interrumpe

        for n, (pregunta, articulo, _) in enumerate(PREGUNTAS, start=1):
            en = preguntar_llm([{"role": "user", "content":
                "Translate into English. Reply only with the translation.\n\n" + pregunta}])
            q_es, q_en = modelo.encode(
                [f"query: {pregunta}", f"query: {en}"], normalize_embeddings=True)
            orden = (vectores @ q_es + vectores @ q_en).argsort()[::-1][:5]
            mejores = [fichas[i] for i in orden]
            contexto = armar_contexto(mejores)

            escribir(f"\n{'=' * 60}\n{n}. {pregunta}  (esperado: {articulo})")
            escribir(f"[traducción] {en}")
            for f in mejores:
                escribir(f"  [usada] {f['titulo']} (pág. {f['pagina']})")
            escribir("\n" + preguntar_llm([
                {"role": "system", "content": INSTRUCCIONES},
                {"role": "user", "content": f"Fragmentos:\n{contexto}\n\nPregunta: {pregunta}"},
            ]))


if __name__ == "__main__":
    main()