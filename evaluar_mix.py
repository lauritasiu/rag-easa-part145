"""Hit@5 y MRR sumando la nota de la pregunta en español y en inglés."""
import numpy as np

from buscar import cargar_fichas
from evaluar import PREGUNTAS as ES, es_buena
from evaluar_en import PREGUNTAS as EN


def main():
    from sentence_transformers import SentenceTransformer

    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    fichas = cargar_fichas()
    modelo = SentenceTransformer("intfloat/multilingual-e5-small")
    vectores = modelo.encode(
        [f"passage: {f['titulo']}\n{f['texto']}" for f in fichas],
        normalize_embeddings=True, show_progress_bar=True)

    aciertos, suma = 0, 0.0
    for n, ((es, articulo, frase), (en, _, _)) in enumerate(zip(ES, EN), start=1):
        q_es, q_en = modelo.encode([f"query: {es}", f"query: {en}"], normalize_embeddings=True)
        orden = (vectores @ q_es + vectores @ q_en).argsort()[::-1]
        posicion = next((p for p, i in enumerate(orden, start=1)
                         if es_buena(fichas[i], articulo, frase)), None)
        if posicion and posicion <= 5:
            aciertos += 1
            suma += 1 / posicion
        print(f"{n}. posición {posicion} | {es}")

    print(f"\nHit@5: {aciertos / len(ES):.2f}   MRR: {suma / len(ES):.2f}")


if __name__ == "__main__":
    main()
