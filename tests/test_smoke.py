import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.preprocessing import to_grayscale, make_qpie, make_frqi

def test_state_shapes_and_norms():
    x = np.zeros((3, 28, 28), dtype=np.uint8)
    x[:, 10:15, 10:15] = 255
    g = to_grayscale(x)
    q = make_qpie(g, 32)
    f = make_frqi(g, 32)
    assert q.shape == (3, 1024)
    assert f.shape == (3, 2048)
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(f, axis=1), 1.0)
