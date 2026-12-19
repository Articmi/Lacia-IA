# Guia de entrenamiento (Fase 4)

    pip install -r requirements.txt
    python scripts/train_experiment.py                 # usa config/brain.toml
    python scripts/train_experiment.py --steps 300 --run-name prueba --threads 2
    python scripts/train_experiment.py --resume        # continua desde el ultimo checkpoint de la corrida
    python scripts/prepare_dataset.py datasets/general/corpus_es_inicial.txt

## Afinamiento conversacional Fase 5

    python wiki2.py
    python scripts/prepare_aya.py
    python scripts/prepare_conversations.py
    python scripts/train_conversation.py --run-name fase5_sft_aya_v1 --steps 400 --threads 2
    python scripts/evaluate_conversation.py models/checkpoints/fase5_sft_aya_v1/<checkpoint_mejor>.npz

`wiki2.py` busca hasta 3000 pares OASST1 en español con revisión positiva y puntuación de calidad; descarta eliminados, señales de calidad bajas y banderas de contenido. En la copia actual, 713 pares pasaron los filtros. Exporta JSONL con IDs de mensaje/árbol y licencia Apache-2.0. `prepare_conversations.py` combina ese archivo con los pares propios, elimina duplicados exactos y escribe un manifiesto de fuentes/licencias.

`prepare_aya.py` transmite Aya Collection en español (código `spa`), fija la revisión de origen y filtra entradas vacías, corruptas, fuera de longitud y preguntas duplicadas. Exporta hasta 3000 pares con procedencia y licencia Apache-2.0; la configuración general ocupa unos 134 MB de descarga. Aya incluye tareas variadas y no solo conversación abierta, así que evalúa la coherencia en prompts no usados antes de conectar un checkpoint. El entrenador informa si algún ejemplo no cabe en el vocabulario del checkpoint.

## Experimento BPE (cerebro nuevo)

El BPE propio reduce la cantidad de tokens de texto, pero su vocabulario no es compatible con los checkpoints de caracteres. Entrena desde cero con el corpus de Fase 4; el corpus conversacional se usa para aprender el vocabulario, no para el preentrenamiento:

    python scripts/train_experiment.py --run-name fase5_bpe_pretrain_v1 --steps 1500 --threads 2 --tokenizer bpe --tokenizer-vocab-size 512 --tokenizer-data datasets/processed/conversacion_fase5.txt
    python scripts/train_conversation.py --run-name fase5_bpe_sft_v1 --checkpoint models/checkpoints/fase5_bpe_pretrain_v1/<checkpoint_mejor>.npz --steps 400 --threads 2
    python scripts/evaluate_conversation.py models/checkpoints/fase5_bpe_sft_v1/<checkpoint_mejor>.npz

Usa nombres de corrida nuevos. El entrenamiento BPE no sustituye ni activa el respaldo neuronal existente; evalúa las respuestas antes de conectarlo.

El entrenador supervisado separa pares completos para validación, calcula la pérdida solo sobre la respuesta e incluye EOS para finalizar la generación. Extiende la codificación posicional de 64 a 128 sin cambiar los pesos aprendidos. El respaldo neural debe mantenerse desactivado hasta que la evaluación muestre respuestas coherentes.

Por defecto, `train_conversation.py` limita Aya al 25% de los pares mediante una muestra reproducible; OASST1 y los datos propios no se reducen. Usa `--max-aya-share 1` para desactivar el límite. El conjunto `datasets/conversations/eval_fase5.jsonl` queda fuera del entrenamiento y compara referencia y generación; revísalo con personas, no como una métrica semántica automática.

Para una comparación Char/BPE justa, filtra ambos entrenamientos al vocabulario Char común y usa la misma semilla y fuentes:

    python scripts/train_conversation.py --run-name <corrida_char> --checkpoint models/checkpoints/fase4_v2/ckpt_0001500.npz --steps 400 --threads 2 --max-aya-share 0.25 --seed 17 --common-tokenizer-checkpoint models/checkpoints/fase4_v2/ckpt_0001500.npz
    python scripts/train_conversation.py --run-name <corrida_bpe> --checkpoint models/checkpoints/fase5_bpe_pretrain_v1/ckpt_0001500.npz --steps 400 --threads 2 --max-aya-share 0.25 --seed 17 --common-tokenizer-checkpoint models/checkpoints/fase4_v2/ckpt_0001500.npz
    python scripts/evaluate_conversation.py models/checkpoints/<corrida_char>/<checkpoint_mejor>.npz --output models/checkpoints/<corrida_char>/evaluation.jsonl
    python scripts/evaluate_conversation.py models/checkpoints/<corrida_bpe>/<checkpoint_mejor>.npz --output models/checkpoints/<corrida_bpe>/evaluation.jsonl

- Checkpoints en `models/checkpoints/<corrida>/ckpt_XXXXXXX.{npz,json}`; nunca se sobrescriben. Metricas en `metrics.jsonl`.
- Evalua siempre con datos no usados para entrenar y compara con un baseline unigrama.
- Elige el mejor checkpoint por perdida de validacion, no por la de entrenamiento.
- Si val_loss sube mientras train_loss baja, hay sobreajuste (ver `exp001_1500pasos_sobreajuste`).
- Verificacion matematica: `python -m unittest discover -s tests -v` (incluye diferencias finitas).
