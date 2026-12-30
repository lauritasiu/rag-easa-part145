"""Buscar las fichas más parecidas a una pregunta."""
"""Paso 4: buscar las fichas más parecidas a una pregunta."""
import json
import re
from pathlib import Path

CARPETA = Path(__file__).parent
MAXIMO = 1500  # caracteres por ficha, para no pasar el límite del modelo


def partir(texto, maximo=MAXIMO):
    """Junta líneas hasta llenar una ficha; si puede, corta en una línea vacía."""
    partes, actual = [], ""
    for linea in texto.split("\n"):
        while len(linea) > maximo:  # por si una línea es enorme
            partes.append(linea[:maximo])
            linea = linea[maximo:]
        lleno = len(actual) + len(linea) + 1 > maximo
        buen_corte = not linea and len(actual) > maximo * 0.7
        if actual and (lleno or buen_corte):
            partes.append(actual.strip())
            actual = ""
        actual += linea + "\n"
    partes.append(actual.strip())
    return [p for p in partes if p]


def por_apartados(t):
    """En la norma, separa los apartados (a), (b)... y sus puntos (1), (2)..."""
    if t["tipo"] != "norma":
        return [t["texto"]]
    fichas = []
    for apartado in re.split(r"\n(?=\([a-h]\) )", t["texto"]):
        entrada, *puntos = re.split(r"\n(?=\(\d+\) )", apartado)
        # cada punto repite la frase que lo introduce, para no perder el contexto
        fichas += [f"{entrada}\n{p}" for p in puntos] or [entrada]
    return [f for f in fichas if f.strip()]


def cargar_fichas():
    trozos = json.loads((CARPETA / "trozos.json").read_text(encoding="utf-8"))
    return [{**t, "texto": parte, "completo": t["texto"]}
            for t in trozos
            for apartado in por_apartados(t)
            for parte in partir(apartado)]


def armar_contexto(mejores, maximo=4000):
    """Busca con fichas pequeñas, pero entrega el artículo entero si no es muy largo."""
    bloques = []
    for f in mejores:
        texto = f["completo"] if len(f["completo"]) <= maximo else f["texto"]
        bloque = f"[{f['titulo']} | tipo: {f['tipo']} | pág. {f['pagina']}]\n{texto}"
        if bloque not in bloques:  # varias fichas pueden venir del mismo artículo
            bloques.append(bloque)
    return "\n\n".join(bloques)


def main():
    from sentence_transformers import SentenceTransformer

    fichas = cargar_fichas()
    modelo = SentenceTransformer("intfloat/multilingual-e5-small")
    # Este modelo pide el prefijo "passage: " para textos y "query: " para preguntas
    vectores = modelo.encode(
        [f"passage: {f['titulo']}\n{f['texto']}" for f in fichas],
        normalize_embeddings=True, show_progress_bar=True)

    while pregunta := input("\nPregunta (Enter para salir): ").strip():
        q = modelo.encode(f"query: {pregunta}", normalize_embeddings=True)
        notas = vectores @ q  # similitud: cuanto más alta, más parecido
        for i in notas.argsort()[::-1][:5]:
            f = fichas[i]
            print(f"\n{notas[i]:.3f} | {f['titulo']} (pág. {f['pagina']})")
            print(f["texto"][:200])


if __name__ == "__main__":
    main()