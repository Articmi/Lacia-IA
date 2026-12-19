# LACIA AI — v0.5.5 (Fase 5: personalidad y conversación)

IA modular desarrollada desde cero. Incluye motor neuronal NumPy propio con embeddings,
codificación posicional, atención causal multi-cabeza, bloques decoder, normalización,
conexiones residuales y generación por muestreo.

## Uso (Windows 10, Python 3.14)
    python app.py
    python -m unittest discover -s tests -v

## Primeros pasos
- Registra tu nombre como creador: `/creator set <tu nombre>` (LACIA no inventa este dato).
- `/help` lista los comandos. `/system` muestra el hardware y el perfil elegido.

## Preentrenamiento
    python scripts/prepare_dataset.py datasets/general/corpus_es_inicial.txt
    python scripts/train_experiment.py --steps 300 --run-name fase4 --threads 2

Experimento nuevo con tokenizador BPE (no reutiliza pesos de checkpoints de caracteres):
    python scripts/train_experiment.py --run-name fase5_bpe_pretrain_v1 --steps 1500 --threads 2 --tokenizer bpe --tokenizer-vocab-size 512 --tokenizer-data datasets/processed/conversacion_fase5.txt

## Conversación
La conversación neuronal usa el checkpoint configurado en `config/lacia.toml`.
Las respuestas de identidad, creador, hardware y personalidad siguen siendo deterministas.

Preparar dataset conversacional:
    python wiki2.py
    python scripts/prepare_conversations.py

Afinar desde el checkpoint 1500:
    python scripts/train_conversation.py --run-name fase5_sft_v1 --steps 400 --threads 2

Evaluar respuestas:
    python scripts/evaluate_conversation.py models/checkpoints/<corrida>/<checkpoint_mejor>.npz --output models/checkpoints/<corrida>/evaluation.jsonl

La evaluación usa un conjunto fijo independiente del entrenamiento y guarda referencias junto con las respuestas generadas para revisión manual.
