"""Trocear la Part-145 por artículos, AMC y GM."""
import json
import re
from pathlib import Path

CARPETA = Path(__file__).parent
PRIMERA, ULTIMA = 343, 510  # páginas de la Part-145: compruébalas en tu PDF
FORMULARIOS = range(498, 507)  # plantillas EASA Form 6 y Form 2: se omiten

# Un título empieza la línea: "145.A.30 Personnel...", "AMC1 145.A.30(e) ...", "GM 145.B.300 ..."
TITULO = re.compile(r"^(?:(AMC|GM)\d* )?(145\.[AB]\.\d+)(?:\([a-z0-9]+\))* +[A-Z]")
# Título de apéndice: "Appendix IV — Conditions...", "AMC1 Appendix III — ..."
APENDICE = re.compile(r"^(?:(AMC)\d* )?(Appendix [IVX]+)(?: to AMC\d* [^—]+?)? — ")
NORMA = re.compile(r"^(?:Regulation \(EU\)|ED Decision) \S+$")
RUIDO = re.compile(r"^(?:R|ORGANISATION REQUIREMENTS|SECTION [AB] .*|ANNEX II.*|APPENDICES TO .*)$")


def trocear(paginas):
    trozos, actual = [], None
    for p in paginas:
        if not PRIMERA <= p["pagina"] <= ULTIMA or p["pagina"] in FORMULARIOS:
            continue
        for linea in p["texto"].split("\n"):
            m = TITULO.match(linea)
            ap = APENDICE.match(linea)
            if ap:
                actual = {"articulo": ap[2], "tipo": ap[1] or ("AMC" if " to AMC" in linea else "apéndice"),
                          "titulo": linea, "pagina": p["pagina"], "fuentes": [], "texto": ""}
                trozos.append(actual)
            elif m:
                actual = {"articulo": m[2], "tipo": m[1] or "norma", "titulo": linea,
                          "pagina": p["pagina"], "fuentes": [], "texto": ""}
                trozos.append(actual)
            elif actual is None or RUIDO.match(linea):
                continue
            elif NORMA.match(linea):
                if linea not in actual["fuentes"]:
                    actual["fuentes"].append(linea)
            else:
                actual["texto"] += linea + "\n"
    for t in trozos:
        t["texto"] = re.sub(r"\n{3,}", "\n\n", t["texto"]).strip()
    return [t for t in trozos if t["texto"]]


def main():
    paginas = json.loads((CARPETA / "paginas.json").read_text(encoding="utf-8"))
    trozos = trocear(paginas)
    (CARPETA / "trozos.json").write_text(
        json.dumps(trozos, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(trozos)} trozos")


if __name__ == "__main__":
    main()