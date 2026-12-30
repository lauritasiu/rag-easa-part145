"""Paso 6: medir la búsqueda con preguntas de respuesta conocida (Hit@5 y MRR)."""
import numpy as np

from buscar import cargar_fichas

# (pregunta, artículo correcto, frase que debe contener la ficha buena)
PREGUNTAS = [
    ("How long must the organisation keep detailed maintenance records?",
     "145.A.55", "3 years from the date"),
    ("What must the accountable manager do?",
     "145.A.30", "appoint an accountable manager"),
    ("How often must certifying staff receive recurrent training?",
     "145.A.35", "sufficient recurrent training"),
    ("What needs to be checked after completing a maintenance job?",
     "145.A.48", "general verification"),
    ("What happens with tasks that continue after a shift changeover?",
     "145.A.47", "shift or personnel changeover"),
    ("How long must management system records and contracts be kept?",
     "145.A.55", "minimum period of 5 years"),
    ("How much recent maintenance experience do certifying staff need?",
     "145.A.35", "at least 6 months of actual"),
    ("What is a sign-off and how is it different from a CRS?",
     "145.A.48", "statement issued by the"),
]


def es_buena(ficha, articulo, frase):
    texto = " ".join(ficha["texto"].split())  # ignora saltos de línea
    return ficha["articulo"] == articulo and frase in texto


def main():
    from sentence_transformers import SentenceTransformer

    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    fichas = cargar_fichas()
    modelo = SentenceTransformer("intfloat/multilingual-e5-small")
    vectores = modelo.encode(
        [f"passage: {f['titulo']}\n{f['texto']}" for f in fichas],
        normalize_embeddings=True, show_progress_bar=True)

    aciertos, suma = 0, 0.0
    for n, (pregunta, articulo, frase) in enumerate(PREGUNTAS, start=1):
        q = modelo.encode(f"query: {pregunta}", normalize_embeddings=True)
        orden = (vectores @ q).argsort()[::-1]
        posicion = next((p for p, i in enumerate(orden, start=1)
                         if es_buena(fichas[i], articulo, frase)), None)
        if posicion and posicion <= 5:
            aciertos += 1
            suma += 1 / posicion
        marca = "OK   " if posicion and posicion <= 5 else "FALLO"
        print(f"{marca} {n}. posición {posicion} | {pregunta}")

    total = len(PREGUNTAS)
    print(f"\nFichas: {len(fichas)}")
    print(f"Hit@5: {aciertos / total:.2f}   MRR: {suma / total:.2f}")


if __name__ == "__main__":
    main()