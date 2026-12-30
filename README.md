# Asistente de normativa EASA Part-145 (RAG)

Pregunta en español sobre la normativa de organizaciones de mantenimiento aeronáutico y
recibe una respuesta con el artículo y la página de origen.

> Proyecto de aprendizaje. No usar para decisiones de mantenimiento: comprobar siempre la fuente oficial.

![Interfaz del asistente](captura.png)

## Cómo funciona

1. **Extracción** del PDF a texto (`extraer_directo.py`).
2. **Troceado** por artículos, AMC, GM y apéndices (`trocear.py`).
3. **Búsqueda** con `multilingual-e5-small`, combinando la pregunta en español y su traducción al inglés (`buscar.py`).
4. Se busca con fichas pequeñas y se entrega al modelo el artículo completo si no es muy largo.
5. **Respuesta** con un LLM a través de Ollama (`responder.py`, variable `LLM`).
6. **Interfaz** en Streamlit (`app.py`).

## Resultados

Búsqueda (¿está la ficha correcta entre las 5 primeras?):

| Conjunto | Preguntas | Hit@5 | MRR |
|---|---|---|---|
| Ajuste (usadas para mejorar el sistema) | 8 | 1,00 | 0,88 |
| Preguntas nuevas, examen 1 | 20 | 0,70 | 0,60 |
| Preguntas nuevas, examen 2 | 10 | 0,60 | 0,32 |

Las cifras representativas son las de preguntas nuevas. Cada una se midió con la versión
del sistema de ese momento, así que no son una comparación exacta entre sí.

Respuestas, revisadas a mano: en el examen 2, 6 correctas, 1 parcial y 3 incorrectas.

## Qué aprendí

- **El troceado importa mucho:** separar apartados y puntos mejoró la búsqueda.
- **Trocear demasiado quita contexto:** se perdían frases introductorias; lo resolví entregando el artículo completo.
- **Una cita no garantiza que sea correcta:** un apéndice mal etiquetado produjo una respuesta convincente y falsa.
- **Medir con las mismas preguntas con las que ajustas engaña:** de 1,00 bajó a 0,70 con preguntas nuevas.

## Limitaciones y próximos pasos

- La búsqueda falla con preguntas coloquiales. Probar un *reranker* o un modelo de *embeddings* mayor.
- A veces cita mal el apartado o añade información no pedida.
- El conjunto de evaluación es pequeño y conviene que lo amplíen otras personas.

## Cómo ejecutarlo

1. Descargar de la web de EASA las *Easy Access Rules for Continuing Airworthiness* (edición usada: septiembre de 2025) y guardarlas como `part145.pdf`.
   Las páginas de `trocear.py` corresponden a esa edición.
2. Instalar [Ollama](https://ollama.com) y el modelo indicado en `responder.py`.
3. Ejecutar:

```bash
python3 -m pip install -r requirements.txt
python3 extraer_directo.py
python3 trocear.py
python3 -m streamlit run app.py
```

Evaluación: `python3 evaluar_test.py` y `python3 examen2.py`.
