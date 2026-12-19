# Changelog
## 0.5.6 — Comparacion conversacional controlada
- Limite reproducible de Aya al 25% por defecto, sin reducir OASST1 ni datos propios.
- Conjunto de evaluacion independiente con referencias y exportacion de generaciones para revision.
- Filtro opcional de vocabulario comun para comparar tokenizadores con los mismos ejemplos.
## 0.5.5 — Tokenizador BPE experimental
- Tokenizador BPE propio con serializacion, huella y carga compatible junto al tokenizador de caracteres.
- Entrenamiento desde cero puede aprender BPE con textos extra; afinamiento/evaluacion cargan el tokenizador del checkpoint.
## 0.5.4 — Nueva fuente Aya en español
- Importador en streaming de Aya Collection, con revision fija, filtros basicos y procedencia por fila.
- La preparacion y el entrenamiento conversacional incluyen el JSONL Aya junto con OASST1 y pares propios.
## 0.5.3 — Dataset conversacional ampliado
- Cap OASST1 subido a 3000 con requisito de puntuacion de calidad.
- Nueva corrida desde Fase 4 con 773 pares totales y perdida supervisada en respuestas.
## 0.5.2 — Afinamiento supervisado por turnos
- Perdida enmascarada para optimizar solo tokens de respuesta.
- Entrenador conversacional con separacion train/validacion por pares y parada temprana.
- EOS entrenado y usado para terminar la generacion; BOS configurable para dialogo.
- Extension compatible del contexto posicional de 64 a 128.
- CLI independiente `train_conversation.py`.
## 0.5.1 — Importacion OASST1 revisada
- Descarga por streaming, filtros de revision/calidad y deduplicacion para pares espanoles.
- Exportacion JSONL con metadatos de licencia y procedencia por mensaje/arbol.
- Preparador de Fase 5 combina JSONL propios y OASST1 y produce manifiesto de fuentes.
- Pruebas para filtros de calidad, seleccion por rank y combinacion de fuentes.
## 0.5.0 — Fase 5: personalidad y conversación
- Contexto conversacional persistente durante la sesión.
- Carga opcional del checkpoint neuronal configurado.
- Respaldo neural separado de las respuestas deterministas de identidad y entorno.
- Preparador de pares pregunta-respuesta para entrenamiento conversacional.
- Comando `/brain` ampliado con estado del modelo conectado.
## 0.4.0 — Fase 4: corpus y preentrenamiento
- Administrador de datasets con normalizacion NFC, validacion UTF-8 y caracteres de control.
- Preparacion reproducible de corpus y manifiestos con SHA-256 y procedencia.
- Script CLI `prepare_dataset.py`.
- Cobertura de validacion y recuperacion de corpus.
## 0.3.0 — Fase 3: Transformer propio completo
- Validacion explicita de configuracion del Transformer.
- Mascaras y atencion causal reutilizables.
- Alias de bloque Decoder y exportaciones publicas de las capas.
- Generacion con top-k/top-p y validacion de parametros.
- Pruebas específicas de componentes del Transformer.
## 0.2.0 — Fase 2: primer cerebro neuronal
- Tokenizador de caracteres, Transformer decoder-only con backprop manual, AdamW, entrenador con checkpoints/reanudacion, evaluador.
- Corpus inicial propio (`datasets/general/corpus_es_inicial.txt`) con manifiesto de procedencia.
- Terminal: `/brain`, `/training` leen el ultimo checkpoint.
## 0.1.0 — Fase 1: fundacion
