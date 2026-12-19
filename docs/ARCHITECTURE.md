# Arquitectura — LACIA NEURAL ENGINE (Fase 3)

Transformer decoder-only, pre-LayerNorm, implementado solo con NumPy (sin frameworks de IA, sin pesos externos).

    ids -> Embedding -> + posicional sinusoidal -> [LN -> MHA causal -> +res -> LN -> FFN(GELU) -> +res] x N -> LN -> Linear -> logits

- Cada capa guarda en `forward` lo necesario y calcula su `backward` a mano (`src/lacia/brain/`).
- `Module` agrupa parametros y gradientes; el optimizador (AdamW) actualiza los arrays in situ.
- Entropia cruzada: gradiente `(softmax - one_hot)/N`. Recorte global de gradiente.
- Inicializacion: Xavier normal (lineales; las proyecciones residuales escaladas por `1/sqrt(2N)`), N(0, 0.02) en embeddings y cabeza.
- Peso del `k.b` (sesgo de la clave): su gradiente es exactamente 0 (la softmax es invariante a una constante por fila); es normal y la verificacion lo contempla.
- Cambiar vocabulario, `d_model`, capas, etc. = **nueva version del cerebro** (el checkpoint lo rechaza si no coincide).
- `CharTokenizer` sigue soportando checkpoints existentes. `BPETokenizer` aprende fusiones de caracteres frecuentes y se carga por su tipo guardado; al cambiar de tokenizador hay que preentrenar un cerebro nuevo.
- Componentes publicos disponibles: embeddings, posicion sinusoidal, atencion escalada causal, bloques decoder pre-LN, FFN, normalizacion y capa de salida.
- Generacion autoregresiva soporta temperatura, top-k, nucleus sampling (top-p) y semillas reproducibles.

## Fase 4 — corpus y preentrenamiento

- `DatasetManager.prepare()` valida UTF-8, NFC y caracteres de control, combina fuentes locales y escribe un corpus procesado.
- Cada preparacion genera un manifiesto JSON con SHA-256, cantidad de caracteres y procedencia.
- La configuracion de entrenamiento usa `datasets/processed/corpus_fase4.txt`.
- Los checkpoints conservan pesos, estado de AdamW, configuracion del modelo y huella del tokenizador.
- Para un experimento BPE, aprende el vocabulario con el corpus de Fase 4 y los textos conversacionales, preentrena desde cero y despues afina con `train_conversation.py`.
