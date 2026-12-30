"""Examen final: 20 preguntas nuevas, con la misma búsqueda que responder.py."""
import numpy as np

from buscar import cargar_fichas
from evaluar import es_buena
from responder import preguntar_llm

PREGUNTAS = [
    ("¿Cada herramienta y equipo de test tiene que estar calibrado?", "145.A.40", "calibrated according to"),
    ("Si el fabricante pide un útil concreto, ¿puedo usar otro?", "145.A.40", "specifies a particular tool"),
    ("¿Cuándo se considera que un componente es irrecuperable?", "145.A.42", "categorised as unsalvageable"),
    ("He visto un error en el manual, ¿qué hay que hacer?", "145.A.45", "inaccurate, incomplete or ambiguous"),
    ("¿Se pueden cambiar las instrucciones de mantenimiento?", "145.A.45", "only modify maintenance instructions"),
    ("¿Qué dice la norma sobre las work cards?", "145.A.45", "common work card"),
    ("¿Hay que tener en cuenta la fatiga al montar los turnos?", "145.A.47", "threat of fatigue"),
    ("¿Qué pasa con los equipos externos que vienen a trabajar al hangar?", "145.A.47", "external working teams"),
    ("¿Qué se exige después de una tarea crítica?", "145.A.48", "error-capturing method is implemented"),
    ("¿Se puede volar antes de emitir el CRS?", "145.A.50", "issued before flight"),
    ("Si durante una revisión aparece un defecto nuevo, ¿a quién se avisa?", "145.A.50", "New defects or incomplete"),
    ("¿Hay que dar copia del CRS al operador?", "145.A.55", "copy of each certificate of release to service to the"),
    ("Si la organización cierra, ¿qué pasa con los registros?", "145.A.55", "terminates its operation"),
    ("¿A quién se reporta un suceso que pone en peligro un avión?", "145.A.60", "report to its competent authority"),
    ("¿Se puede cambiar al accountable manager sin permiso de la autoridad?", "145.A.85", "changes of the persons"),
    ("Nos han puesto un finding en una auditoría, ¿qué tenemos que hacer?", "145.A.95", "root cause"),
    ("¿Puede un inspector de la autoridad entrar a cualquier sitio?", "145.A.140", "access to any facility"),
    ("¿Es obligatorio tener hangar para mantenimiento base?", "145.A.25", "aircraft hangars are both available"),
    ("¿Quién puede hacer un NDT?", "145.A.30", "appropriately qualified for the particular"),
    ("¿Hace falta planificar las horas-hombre?", "145.A.30", "maintenance man-hour plan"),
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
    for n, (es, articulo, frase) in enumerate(PREGUNTAS, start=1):
        en = preguntar_llm([{"role": "user", "content":
            "Translate into English. Reply only with the translation.\n\n" + es}])
        q_es, q_en = modelo.encode([f"query: {es}", f"query: {en}"], normalize_embeddings=True)
        orden = (vectores @ q_es + vectores @ q_en).argsort()[::-1]
        posicion = next((p for p, i in enumerate(orden, start=1)
                         if es_buena(fichas[i], articulo, frase)), None)
        if posicion and posicion <= 5:
            aciertos += 1
            suma += 1 / posicion
        print(f"{n}. posición {posicion} | {es}")

    total = len(PREGUNTAS)
    print(f"\nHit@5: {aciertos / total:.2f}   MRR: {suma / total:.2f}")


if __name__ == "__main__":
    main()