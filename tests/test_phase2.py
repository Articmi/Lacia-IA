import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lacia.brain.activations import gelu, gelu_grad, softmax  # noqa: E402
from lacia.brain.attention import causal_mask, scaled_dot_product_attention  # noqa: E402
from lacia.brain.backpropagation import clip_grad_norm, gradient_check  # noqa: E402
from lacia.brain.inference import generate  # noqa: E402
from lacia.brain.loss import cross_entropy, masked_cross_entropy  # noqa: E402
from lacia.brain.neural_engine import ModelConfig, NeuralEngine  # noqa: E402
from lacia.brain.positional_encoding import PositionalEncoding  # noqa: E402
from lacia.brain.optimizer import AdamW, lr_schedule  # noqa: E402
from lacia.brain.transformer import DecoderBlock, TransformerBlock  # noqa: E402
from lacia.core.conversation import ConversationManager  # noqa: E402
from wiki2 import extract_pairs  # noqa: E402
from prepare_aya import extract_aya_pairs  # noqa: E402
from lacia.brain.tokenizer import BPETokenizer, CharTokenizer, load_tokenizer  # noqa: E402
from lacia.brain.tokenizer import BOS, EOS  # noqa: E402
from lacia.trainer.checkpoint import latest_checkpoint_meta, load_checkpoint, save_checkpoint  # noqa: E402
from lacia.trainer.dataset import DatasetError, DatasetManager, limit_conversation_source_share, load_text, prepare_conversation_jsonl, prepare_conversation_sources, sha256_text, split_text, validate_text  # noqa: E402
from lacia.trainer.trainer import TrainConfig, Trainer  # noqa: E402
from lacia.trainer.conversation import (
    collate_conversation_examples,
    encode_conversation_pairs,
    filter_pairs_to_tokenizer,
    split_conversation_pairs,
)  # noqa: E402

TEXT = "el niño come ñoquis. ¿Qué día es hoy? Hoy es lunes. " * 8


def small_engine(dtype="float64", layers=2, seed=1, text=TEXT):
    tok = CharTokenizer.from_text(text)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_heads=2, n_layers=layers, d_ff=32, max_seq_len=16, dtype=dtype)
    return NeuralEngine(cfg, tok, seed=seed), tok


class TestTokenizer(unittest.TestCase):
    def test_roundtrip_and_special(self):
        tok = CharTokenizer.from_text(TEXT)
        s = "¿Qué día es hoy? niño."
        self.assertEqual(tok.decode(tok.encode(s)), s)
        self.assertEqual(tok.encode("☃"), [1])  # <unk>
        self.assertEqual(tok.decode(tok.encode("hoy", add_bos=True, add_eos=True)), "hoy")

    def test_extend_keeps_ids_and_save_load(self):
        tok = CharTokenizer.from_text("abc")
        before = tok.encode("abc")
        self.assertEqual(tok.extend("abcd€"), ["d", "€"])
        self.assertEqual(tok.encode("abc"), before)
        p = Path(tempfile.mkdtemp()) / "tok.json"
        tok.save(p)
        self.assertEqual(CharTokenizer.load(p).fingerprint(), tok.fingerprint())

    def test_bpe_roundtrip_compresses_repeated_text_and_loads(self):
        text = "casa casas casa. conversación conversacion. " * 8
        tok = BPETokenizer.from_text(text, vocab_size=32)
        ids = tok.encode(text)
        self.assertEqual(tok.decode(ids), text)
        self.assertLess(len(ids), len(text))
        p = Path(tempfile.mkdtemp()) / "bpe.json"
        tok.save(p)
        loaded = load_tokenizer(p)
        self.assertEqual(loaded.fingerprint(), tok.fingerprint())
        self.assertEqual(loaded.decode(loaded.encode(text)), text)

    def test_bpe_rejects_vocab_smaller_than_base_alphabet(self):
        with self.assertRaises(ValueError):
            BPETokenizer.from_text("abc", vocab_size=6)


class TestMath(unittest.TestCase):
    def test_masked_cross_entropy_ignores_prompt_tokens(self):
        logits = np.random.default_rng(4).normal(size=(1, 3, 5))
        targets = np.array([[1, 2, 3]])
        mask = np.array([[False, True, True]])
        loss, grad = masked_cross_entropy(logits, targets, mask)
        changed = logits.copy()
        changed[0, 0] += 1000
        changed_loss, _ = masked_cross_entropy(changed, targets, mask)
        self.assertAlmostEqual(loss, changed_loss)
        np.testing.assert_array_equal(grad[0, 0], np.zeros(5))
        eps = 1e-6
        plus, minus = logits.copy(), logits.copy()
        plus[0, 1, 2] += eps
        minus[0, 1, 2] -= eps
        numeric = (masked_cross_entropy(plus, targets, mask)[0]
                   - masked_cross_entropy(minus, targets, mask)[0]) / (2 * eps)
        self.assertAlmostEqual(grad[0, 1, 2], numeric, places=5)
        with self.assertRaises(ValueError):
            masked_cross_entropy(logits, targets, np.zeros_like(mask))

    def test_generation_can_add_bos_and_stop_on_eos(self):
        tok = CharTokenizer.from_text("Hola")

        class EosModel:
            cfg = type("Config", (), {"max_seq_len": 8})()

            def forward(self, ids):
                self.seen = ids.copy()
                logits = np.full((1, ids.shape[1], tok.vocab_size), -100.0)
                logits[0, -1, EOS] = 100.0
                return logits

        model = EosModel()
        self.assertEqual(generate(model, tok, "Hola", temperature=0, add_bos=True), "Hola")
        self.assertEqual(int(model.seen[0, 0]), BOS)

    def test_phase3_attention_and_position_components(self):
        mask = causal_mask(4)
        np.testing.assert_array_equal(mask, np.array([
            [False, True, True, True],
            [False, False, True, True],
            [False, False, False, True],
            [False, False, False, False],
        ]))
        rng = np.random.default_rng(2)
        q = rng.normal(size=(2, 2, 4, 3))
        k = rng.normal(size=(2, 2, 4, 3))
        v = rng.normal(size=(2, 2, 4, 3))
        out = scaled_dot_product_attention(q, k, v)
        self.assertEqual(out.shape, v.shape)
        pe = PositionalEncoding(8, 16, np.dtype("float64"))
        x = np.zeros((2, 8, 16))
        np.testing.assert_allclose(pe.backward(pe.forward(x)), pe.forward(x))
        self.assertIs(DecoderBlock, TransformerBlock)

    def test_phase3_config_validation(self):
        with self.assertRaises(ValueError):
            ModelConfig(vocab_size=10, d_model=15, n_heads=4)
        with self.assertRaises(ValueError):
            ModelConfig(vocab_size=10, n_heads=0)
        cfg = ModelConfig(vocab_size=10, d_model=16, n_heads=4)
        self.assertGreater(cfg.d_model, 0)

    def test_gelu_grad_numeric(self):
        x = np.linspace(-3, 3, 13)
        num = (gelu(x + 1e-6) - gelu(x - 1e-6)) / 2e-6
        np.testing.assert_allclose(gelu_grad(x), num, atol=1e-7)

    def test_softmax_and_ce_grad(self):
        z = np.random.default_rng(0).normal(size=(2, 3, 5))
        np.testing.assert_allclose(softmax(z).sum(-1), 1.0)
        t = np.array([[0, 1, 2], [3, 4, 0]])
        loss, d = cross_entropy(z, t)
        z2 = z.copy(); z2[0, 1, 3] += 1e-6
        num = (cross_entropy(z2, t)[0] - loss) / 1e-6
        self.assertAlmostEqual(d[0, 1, 3], num, places=5)

    def test_initial_loss_is_ln_vocab(self):
        eng, tok = small_engine()
        rng = np.random.default_rng(0)
        x = rng.integers(0, tok.vocab_size, (4, 12)); y = rng.integers(0, tok.vocab_size, (4, 12))
        loss, _ = cross_entropy(eng.model.forward(x), y)
        self.assertAlmostEqual(loss, math.log(tok.vocab_size), delta=0.1)

    def test_gradient_check_all_tensors(self):
        eng, tok = small_engine()
        rng = np.random.default_rng(0)
        for n, p, _ in eng.model.named_parameters():  # evita gradientes triviales
            if n.endswith(".b"):
                p += rng.normal(0, 0.1, p.shape)
            if n == "head.w":
                p[...] = rng.normal(0, 0.3, p.shape)
        x = rng.integers(0, tok.vocab_size, (3, 10)); y = rng.integers(0, tok.vocab_size, (3, 10))
        report = gradient_check(eng.model, x, y)
        self.assertGreater(len(report), 20)
        self.assertLess(max(report.values()), 1e-5, report)

    def test_causality(self):
        eng, tok = small_engine()
        rng = np.random.default_rng(3)
        x = rng.integers(0, tok.vocab_size, (1, 12))
        a = eng.model.forward(x).copy()
        x2 = x.copy(); x2[0, 8:] = (x2[0, 8:] + 1) % tok.vocab_size  # cambia solo el futuro
        b = eng.model.forward(x2)
        np.testing.assert_allclose(a[0, :8], b[0, :8], atol=1e-12)
        self.assertGreater(np.abs(a[0, 8:] - b[0, 8:]).max(), 1e-6)


class TestOptimizer(unittest.TestCase):
    def test_adamw_step_matches_formula(self):
        p = np.array([[1.0, -2.0]]); g = np.array([[0.5, 0.1]])
        opt = AdamW([("w", p, g)], lr=0.1, weight_decay=0.1)
        opt.step()
        # primer paso: m_hat = g, v_hat = g^2  ->  actualizacion = lr * sign(g) (eps despreciable)
        expect = np.array([[1.0, -2.0]]) * (1 - 0.1 * 0.1) - 0.1 * np.array([[0.5, 0.1]]) / (np.abs([[0.5, 0.1]]) + 1e-8)
        np.testing.assert_allclose(p, expect, atol=1e-12)

    def test_schedule_and_clip(self):
        self.assertAlmostEqual(lr_schedule(5, 1.0, 0.1, 10, 100), 0.5)
        self.assertAlmostEqual(lr_schedule(100, 1.0, 0.1, 10, 100), 0.1)
        g = np.array([3.0, 4.0])
        self.assertAlmostEqual(clip_grad_norm([("a", np.zeros(2), g)], 1.0), 5.0)
        self.assertAlmostEqual(float(np.linalg.norm(g)), 1.0, places=6)


class TestTraining(unittest.TestCase):
    def test_phase5_early_stop_config_is_supported(self):
        cfg = TrainConfig(run_name="phase5", steps=300, early_stop_patience=3)
        self.assertEqual(cfg.early_stop_patience, 3)

    def _data(self, tok):
        ids = np.array(tok.encode(TEXT), dtype=np.int64)
        return ids[: int(len(ids) * 0.9)], ids[int(len(ids) * 0.9):]

    def test_weights_change_and_loss_drops(self):
        eng, tok = small_engine(dtype="float32", layers=1)
        tr, va = self._data(tok)
        w0 = eng.model.tok_emb.params["w"].copy()
        cfg = TrainConfig(run_name="t", steps=150, batch_size=8, seq_len=16, lr=1e-2, min_lr=1e-3,
                          warmup_steps=10, eval_every=50, checkpoint_every=150, log_every=50)
        out = Trainer(eng, tr, va, cfg, Path(tempfile.mkdtemp()), log=lambda *_: None).train()
        self.assertFalse(np.allclose(w0, eng.model.tok_emb.params["w"]))
        self.assertLess(out["final_val"]["loss"], 0.5 * out["initial_val_loss"])

    def test_checkpoint_roundtrip_and_resume_equivalence(self):
        tmp = Path(tempfile.mkdtemp())
        cfg = lambda steps: TrainConfig(run_name="r", steps=steps, batch_size=4, seq_len=16, lr=5e-3, min_lr=5e-4,
                                        warmup_steps=5, eval_every=10, checkpoint_every=10, log_every=10)
        a, tok = small_engine(dtype="float64", layers=1)
        tr, va = self._data(tok)
        Trainer(a, tr, va, cfg(20), tmp / "a", log=lambda *_: None).train()
        b, _ = small_engine(dtype="float64", layers=1)
        Trainer(b, tr, va, cfg(20), tmp / "b", log=lambda *_: None).train(until=10)
        c, _ = small_engine(dtype="float64", layers=1, seed=99)  # pesos distintos; se restauran del checkpoint
        Trainer(c, tr, va, cfg(20), tmp / "b", log=lambda *_: None).train(resume=True)
        for (n, pa, _), (_, pc, _) in zip(a.model.named_parameters(), c.model.named_parameters()):
            np.testing.assert_allclose(pa, pc, atol=1e-12, err_msg=n)
        self.assertEqual(len(list((tmp / "b").glob("ckpt_*.npz"))), 2)  # no se sobrescribe nada
        self.assertEqual(latest_checkpoint_meta(tmp.parent / "none"), None)

    def test_incompatible_checkpoint_rejected(self):
        tmp = Path(tempfile.mkdtemp())
        a, tok = small_engine(layers=1)
        opt = AdamW(a.model.named_parameters())
        npz = save_checkpoint(tmp, 1, a, opt, {})
        other, _ = small_engine(layers=2)
        with self.assertRaises(ValueError):
            load_checkpoint(npz, other)

    def test_checkpoint_can_extend_only_context_length_when_allowed(self):
        tmp = Path(tempfile.mkdtemp())
        base, tok = small_engine(layers=1)
        opt = AdamW(base.model.named_parameters())
        path = save_checkpoint(tmp, 1, base, opt, {})
        cfg = ModelConfig(
            vocab_size=tok.vocab_size, d_model=16, n_heads=2, n_layers=1,
            d_ff=32, max_seq_len=32, dtype="float64",
        )
        extended = NeuralEngine(cfg, tok)
        with self.assertRaises(ValueError):
            load_checkpoint(path, extended)
        load_checkpoint(path, extended, allow_seq_len_extension=True)


class TestConversation(unittest.TestCase):
    def test_disabled_context_manager(self):
        manager = ConversationManager(Path(tempfile.mkdtemp()), {"enabled": False})
        self.assertEqual(manager.status, "deshabilitado")
        self.assertIsNone(manager.respond("Hola"))
        manager.clear()


class TestDataset(unittest.TestCase):
    def test_conversation_source_limit_is_deterministic_and_respects_share(self):
        pairs_by_source = {
            "OpenAssistant/oasst1": [(f"Pregunta OASST {i}", f"Respuesta OASST {i}") for i in range(6)],
            "conjunto propio": [("Pregunta propia", "Respuesta propia")],
            "CohereLabs/aya_collection": [(f"Pregunta Aya {i}", f"Respuesta Aya {i}") for i in range(50)],
        }
        selected, counts = limit_conversation_source_share(
            pairs_by_source, "CohereLabs/aya_collection", 0.25, seed=3
        )
        self.assertEqual(counts["CohereLabs/aya_collection"], 2)
        self.assertLessEqual(counts["CohereLabs/aya_collection"] / len(selected), 0.25)
        repeated, repeated_counts = limit_conversation_source_share(
            pairs_by_source, "CohereLabs/aya_collection", 0.25, seed=3
        )
        self.assertEqual((selected, counts), (repeated, repeated_counts))
        with self.assertRaises(ValueError):
            limit_conversation_source_share(pairs_by_source, "Aya", 0.0)

    def test_aya_extraction_filters_languages_corruption_and_duplicate_prompts(self):
        rows = [
            {"id": 1, "language": "spa", "inputs": "¿Cuál es una pregunta válida?", "targets": "Esta respuesta contiene suficiente texto."},
            {"id": 2, "language": "eng", "inputs": "A valid question in English", "targets": "This answer is long enough."},
            {"id": 3, "language": "spa", "inputs": "¿Cuál es otra pregunta válida?", "targets": "Respuesta dañada\ufffd que debe rechazarse."},
            {"id": 4, "language": "spa", "inputs": "¿Cuál es una pregunta válida?", "targets": "Una respuesta alternativa suficientemente larga."},
            {"id": 5, "language": "spa", "inputs": "¿Qué es esto?", "targets": "No."},
        ]
        pairs, counts = extract_aya_pairs(rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["source"], "CohereLabs/aya_collection")
        self.assertEqual(pairs[0]["license"], "Apache-2.0")
        self.assertEqual(pairs[0]["source_id"], "1")
        self.assertEqual(counts["other_language"], 1)
        self.assertEqual(counts["corrupt_text"], 1)
        self.assertEqual(counts["duplicate_question"], 1)
        self.assertEqual(counts["answer_length"], 1)

    def test_aya_extraction_stops_after_requested_limit(self):
        valid = {
            "id": 1,
            "language": "spa",
            "inputs": "¿Cuál es una pregunta válida?",
            "targets": "Esta respuesta contiene suficiente texto.",
        }
        pairs, counts = extract_aya_pairs(iter([valid, valid]), limit=1)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(counts["scanned"], 1)

    def test_conversation_examples_mask_prompt_and_include_eos(self):
        tok = CharTokenizer.from_text(TEXT + "Usuario: \nLACIA: ")
        pairs = [("¿Qué día es hoy?", "Hoy es lunes.")]
        examples, skipped = encode_conversation_pairs(pairs, tok, 32)
        self.assertEqual(skipped, 0)
        ex = examples[0]
        self.assertTrue(ex.loss_mask.any())
        self.assertEqual(int(ex.targets[-1]), 3)
        first_target = int(np.flatnonzero(ex.loss_mask)[0])
        self.assertGreater(first_target, 0)
        x, y, mask = collate_conversation_examples(examples)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(mask.shape, y.shape)

    def test_conversation_split_is_pair_level_and_reproducible(self):
        pairs = [(f"Pregunta {i}", f"Respuesta {i}") for i in range(20)]
        train_a, val_a = split_conversation_pairs(pairs, 0.2, seed=3)
        train_b, val_b = split_conversation_pairs(pairs, 0.2, seed=3)
        self.assertEqual((train_a, val_a), (train_b, val_b))
        self.assertFalse(set(train_a) & set(val_a))
        self.assertEqual(len(val_a), 4)

    def test_filter_pairs_to_tokenizer_keeps_only_representable_pairs(self):
        tok = CharTokenizer.from_text("Hola.")
        pairs = [("Hola", "Hola."), ("Hola", "Adiós.")]
        filtered, skipped = filter_pairs_to_tokenizer(pairs, tok)
        self.assertEqual(filtered, [pairs[0]])
        self.assertEqual(skipped, 1)

    def test_oasst_quality_filter_and_best_rank_deduplication(self):
        def row(message_id, role, text, parent_id=None, rank=None, quality=0.8, pii=0.0):
            return {
                "message_id": message_id,
                "parent_id": parent_id,
                "role": role,
                "lang": "es",
                "text": text,
                "deleted": False,
                "review_result": True,
                "review_count": 2,
                "rank": rank,
                "tree_state": "ready_for_export",
                "labels": {
                    "name": ["quality", "pii"],
                    "value": [quality, pii],
                },
                "message_tree_id": "tree-1",
            }

        rows = [
            row("p1", "prompter", "¿Qué es una prueba sencilla?"),
            row("a1", "assistant", "Esta respuesta es correcta y suficientemente clara.", "p1", 2, 0.7),
            row("a2", "assistant", "La mejor respuesta es breve, correcta y clara.", "p1", 0, 0.9),
            row("p2", "prompter", "¿Puedes darme una respuesta de ejemplo?"),
            row("a3", "assistant", "Este contenido tiene información privada inventada.", "p2", 0, 0.9, 0.8),
        ]
        pairs = extract_pairs(rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["lacia"], "La mejor respuesta es breve, correcta y clara.")
        self.assertEqual(pairs[0]["license"], "Apache-2.0")

    def test_oasst_pair_without_quality_score_is_rejected(self):
        question = {
            "message_id": "p1", "role": "prompter", "lang": "es",
            "text": "¿Qué es una pregunta de prueba?", "deleted": False,
            "review_result": True, "review_count": 2, "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [0.0]},
        }
        answer = {
            "message_id": "a1", "parent_id": "p1", "role": "assistant", "lang": "es",
            "text": "Esta respuesta no tiene puntuación de calidad.", "deleted": False,
            "review_result": True, "review_count": 2, "rank": 0, "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [0.0]},
        }
        self.assertEqual(extract_pairs([question, answer]), [])

    def test_conversation_sources_merge_deduplicates_and_write_manifest(self):
        d = Path(tempfile.mkdtemp())
        first, second = d / "own.jsonl", d / "oasst.jsonl"
        pair = '{"usuario":"Hola, ¿cómo estás?","lacia":"Estoy funcionando correctamente."}'
        first.write_text(pair + "\n", encoding="utf-8")
        second.write_text(pair + "\n" + '{"usuario":"¿Qué puedes hacer?","lacia":"Puedo ayudarte con preguntas sencillas."}\n',
                          encoding="utf-8")
        out = d / "combined.txt"
        report = prepare_conversation_sources([first, second], out)
        self.assertEqual(report["pairs"], 2)
        self.assertTrue(Path(report["manifest"]).exists())

    def test_phase5_conversation_corpus(self):
        d = Path(tempfile.mkdtemp())
        source = d / "fase5.jsonl"
        source.write_text(
            '{"usuario":"Hola","lacia":"Hola. Me alegra conversar contigo."}\n'
            '{"usuario":"¿Cómo estás?","lacia":"Estoy funcionando correctamente."}\n',
            encoding="utf-8",
        )
        output = d / "processed" / "fase5.txt"
        report = prepare_conversation_jsonl(source, output)
        text = output.read_text(encoding="utf-8")
        self.assertEqual(report["pairs"], 2)
        self.assertIn("Usuario: Hola", text)
        self.assertIn("LACIA: Hola. Me alegra conversar contigo.", text)

    def test_phase4_dataset_validation_and_manifest(self):
        d = Path(tempfile.mkdtemp())
        (d / "datasets").mkdir()
        source = d / "uno.txt"
        source.write_text("hola mundo\n\nLACIA aprende.\n", encoding="utf-8")
        report = validate_text(source.read_text(encoding="utf-8"), "uno")
        self.assertEqual(report["unique_chars"], len(set(source.read_text(encoding="utf-8"))))
        manifest = DatasetManager(d).prepare(
            ["uno.txt"], "datasets/processed/corpus.txt", "datasets/manifests")
        self.assertTrue((d / "datasets" / "processed" / "corpus.txt").exists())
        self.assertEqual(manifest["sha256"], sha256_text((d / "datasets" / "processed" / "corpus.txt").read_text(encoding="utf-8").strip() + "\n"))
        self.assertTrue((d / "datasets" / "manifests" / "corpus.json").exists())

    def test_phase4_invalid_corpus_rejected(self):
        d = Path(tempfile.mkdtemp())
        bad = d / "bad.txt"
        bad.write_text("texto\x00danado", encoding="utf-8")
        with self.assertRaises(DatasetError):
            DatasetManager(d).prepare([bad], d / "corpus.txt")

    def test_invalid_utf8_and_split(self):
        d = Path(tempfile.mkdtemp())
        (d / "bad.txt").write_bytes(b"hola \xff\xfe")
        with self.assertRaises(DatasetError):
            load_text(d / "bad.txt")
        tr, va = split_text("uno dos\n\ntres cuatro\n\ncinco seis\n\nsiete ocho\n", 0.25)
        self.assertTrue(tr and va)
        self.assertEqual(tr + va, "uno dos\n\ntres cuatro\n\ncinco seis\n\nsiete ocho\n")


if __name__ == "__main__":
    unittest.main()
