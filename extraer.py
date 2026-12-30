"""Extraer el texto de un PDF y dejarlo limpio, página a página."""

import json
import re
from pathlib import Path

import pymupdf

CARPETA = Path(__file__).parent
RUTA_PDF = CARPETA / "part145.pdf"  
MARGEN = 0.08  # fracción de la página que se descarta arriba y abajo


def extraer_paginas(ruta_pdf):
    paginas = []
    with pymupdf.open(ruta_pdf) as doc:
        for numero, pagina in enumerate(doc, start=1):
            r = pagina.rect
            zona = pymupdf.Rect(r.x0, r.y0 + r.height * MARGEN,
                                r.x1, r.y1 - r.height * MARGEN)
            texto = pagina.get_text("text", clip=zona, sort=True)
            paginas.append({"pagina": numero, "texto": limpiar(texto)})
    return paginas


def limpiar(texto):
    texto = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", texto)  # une palabras cortadas
    texto = re.sub(r"[ \t]+", " ", texto)                 # espacios repetidos
    texto = re.sub(r" ?\n ?", "\n", texto)                # espacios junto a saltos
    texto = re.sub(r"\n{3,}", "\n\n", texto)              # líneas vacías de más
    return texto.strip()


def main():
    if not RUTA_PDF.exists():
        raise SystemExit(f"No encuentro el PDF en: {RUTA_PDF}")
    paginas = extraer_paginas(RUTA_PDF)
    salida = CARPETA / "paginas.json"
    salida.write_text(json.dumps(paginas, ensure_ascii=False, indent=2), encoding="utf-8")
    vacias = sum(1 for p in paginas if not p["texto"])
    print(f"{len(paginas)} páginas, {vacias} vacías. Guardado en {salida}")


if __name__ == "__main__":
    main()
