# CLAUDE.md — Cosmic Materials Scout (`-anomaly-detector`)

## Cómo trabajar con el usuario

- Responder siempre en español.
- El usuario está estudiando programación: explicar en palabras simples qué se hizo y por qué.
- Revisar el código de terceros (skills, plugins, paquetes) antes de instalarlo.
- No leer ni tocar el repo `cold-movers`: está en revisión de la NASA. Sigue así hasta que el
  usuario diga que lo libera.

## El proyecto

App de Streamlit que busca organización tipo material (agregado, filamento, red, campo crítico…)
en imágenes FITS del cielo y la compara con un nulo de fase (IAAFT). No usa deep learning y
ningún resultado afirma un descubrimiento. Ver `README.md`, `PLAN.md` (incluye la lista «No hacer»)
y `DEPLOY.md` (Streamlit Community Cloud).

## Comandos

```bash
pip install -r requirements.txt   # el contenedor de la nube no las trae instaladas (~1 min)
streamlit run app.py
python3 -m pytest -q              # 282 pruebas, ~5 min
```

Producción usa Python 3.11 (`runtime.txt`); el contenedor de la nube trae 3.13.

## Convenciones

- Mensajes de commit en español.
- Cada cambio agrega una entrada en `CHANGES.md` (qué estaba mal, cómo se verificó, qué lo prueba)
  y pruebas en `tests/`.

## Memoria entre sesiones

Al terminar una sesión con algo que valga la pena recordar, agregar aquí una entrada corta
(fecha, qué se hizo, qué quedó pendiente) y subirla con el resto de los cambios.

- **2026-11-25** — Se instalaron los skills de `academic-research-skills` (deep-research,
  academic-paper, academic-paper-reviewer, academic-pipeline, sr-screener). Quedan permanentes
  gracias al script de configuración del entorno «Default», fijado al commit `18749d8` del repo
  Imbad0202/academic-research-skills. No se instaló `claude-mem`: en la nube su memoria se borra
  con el contenedor y envía toda la actividad a un modelo observador. Este archivo hace de memoria.
- **2026-12-10** — Fuera de este repo (no se tocó su código): guías en PDF del «Taller de IA por
  partes», Tomo 1 (red neuronal, cerebro, agente raw y arnés en 12 piezas, con 58 pruebas de
  calibre y pieza patrón) y «Cuaderno de prompts» (ciclo de 5 prompts, revisiones R1–R7, hoja de
  medición de 13 puntos). Las guías se entregan siempre en PDF. Se actualizó el skill
  `taller-de-ordenes`; vive en `~/.claude/skills` del contenedor y no está en el script del entorno,
  así que se pierde con la sesión (el usuario guarda el archivo `.skill`). El mismo día se
  entregó el Tomo 2 en PDF (piezas 13–30: CNN y autoencoder; RAG en 8 arquitecturas medidas con
  recall@3 y MRR; dos cerebros: revisor, rápido y lento, codificador–decodificador; 156 pruebas,
  subversión 38 de 38). Lección registrada: el autoencoder no pasó sus criterios con 20 semillas
  nuevas (19 de 20) y PCA sí (20 de 20); seis arquitecturas de RAG empataron. Después,
  «Prompts listos, piso por piso» (PDF + 25 `.txt`): por piso, un prompt de fabricación (reglas
  R1–R12, una pieza por paso, FICHA y alto hasta SIGUE / REPARA / ALTO) y uno de revisión (V1–V7,
  con sabotaje); revisiones finales; A (arreglar), I (pedir mi veredicto) y C (corregir con él).
  Se ensayaron corriendo cada comando con git y la pieza patrón; con OpenCode, NO CONCLUYENTE.
  Pendiente: hacer juntos el piso 1 como ensayo.
  Aprender CNN o autoencoders en el Tomo 2 no cambia la decisión de este proyecto de no usar
  deep learning.
