import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
    from lacia.brain.pytorch_model import LaciaGPT
except ImportError:
    torch = None
    LaciaGPT = None


@unittest.skipIf(torch is None, "requiere la dependencia opcional torch")
class TestPyTorchModel(unittest.TestCase):
    def test_tied_embeddings_and_state_dict_round_trip(self):
        model = LaciaGPT(
            vocab_size=32,
            block_size=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        self.assertIs(model.head.weight, model.tok_emb.weight)
        model.eval()
        tokens = torch.tensor([[2, 4, 5]], dtype=torch.long)
        expected = model(tokens)

        restored = LaciaGPT(
            vocab_size=32,
            block_size=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.eval()
        actual = restored(tokens)

        self.assertEqual(tuple(actual.shape), (1, 3, 32))
        self.assertTrue(torch.equal(actual, expected))

    def test_rejects_context_longer_than_position_embeddings(self):
        model = LaciaGPT(
            vocab_size=32,
            block_size=4,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        with self.assertRaisesRegex(ValueError, "block_size"):
            model(torch.tensor([[2, 4, 5, 6, 7]], dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
