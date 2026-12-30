"""Segundo examen: 10 preguntas nuevas. Mide la búsqueda y guarda las respuestas."""
import numpy as np

from buscar import CARPETA, armar_contexto, cargar_fichas
from evaluar import es_buena
from responder import INSTRUCCIONES, preguntar_llm

PREGUNTAS = [
    ("¿Dónde se define el alcance de los trabajos que puede hacer el taller?", "145.A.20", "scope of work shall be specified"),
    ("¿Cómo hay que almacenar las piezas?", "145.A.25", "Secure storage facilities"),
    ("¿Qué edad mínima hay que tener para ser certificador?", "145.A.35", "support staff is 21 years"),
    ("Si me piden la autorización de certificación, ¿tengo que enseñarla?", "145.A.35", "produce their certification authorisation"),
    ("¿Podemos fabricar piezas en el propio taller?", "145.A.42", "fabricate a restricted range of parts"),
    ("¿Hace falta una work order antes de empezar un trabajo?", "145.A.65", "clear maintenance work order or contract"),
    ("¿Quién tiene que firmar la declaración del MOE?", "145.A.70", "statement signed by the accountable manager"),
    ("¿Podemos hacer mantenimiento fuera de nuestras instalaciones aprobadas?", "145.A.75", "locations identified in the certificate"),
    ("Si nos revocan el certificado, ¿qué hay que hacer con él?", "145.A.90", "returned to the competent authority without delay"),
    ("¿Se puede cumplir la norma con un método distinto a los AMC?", "145.A.120", "alternative means of compliance"),
]


def main():
    from sentence_transformers import SentenceTransformer

    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    fichas = cargar_fichas()
    modelo = SentenceTransformer("intfloat/multilingual-e5-small")
    vectores = modelo.encode(
        [f"passage: {f['titulo']}\n{f['texto']}" for f in fichas],
        normalize_embeddings=True, show_progress_bar=True)

    aciertos, suma = 0, 0.0
    with open(CARPETA / "respuestas2.txt", "w", encoding="utf-8") as salida:
        def escribir(texto):
            print(texto)
            salida.write(texto + "\n")
            salida.flush()

        for n, (pregunta, articulo, frase) in enumerate(PREGUNTAS, start=1):
            en = preguntar_llm([{"role": "user", "content":
                "Translate into English. Reply only with the translation.\n\n" + pregunta}])
            q_es, q_en = modelo.encode(
                [f"query: {pregunta}", f"query: {en}"], normalize_embeddings=True)
            orden = (vectores @ q_es + vectores @ q_en).argsort()[::-1]
            posicion = next((p for p, i in enumerate(orden, start=1)
                             if es_buena(fichas[i], articulo, frase)), None)
            if posicion and posicion <= 5:
                aciertos += 1
                suma += 1 / posicion
            contexto = armar_contexto([fichas[i] for i in orden[:5]])

            escribir(f"\n{'=' * 60}\n{n}. {pregunta}  (esperado: {articulo}, posición {posicion})")
            escribir("\n" + preguntar_llm([
                {"role": "system", "content": INSTRUCCIONES},
                {"role": "user", "content": f"Fragmentos:\n{contexto}\n\nPregunta: {pregunta}"},
            ]))

        total = len(PREGUNTAS)
        escribir(f"\nHit@5: {aciertos / total:.2f}   MRR: {suma / total:.2f}")


if __name__ == "__main__":
    main()