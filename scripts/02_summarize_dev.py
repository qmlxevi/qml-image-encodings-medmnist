import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmed.config import load_config
from qmed.summary import summarize_dev

cfg = load_config(ROOT / "configs/primary.yaml")
df = summarize_dev(cfg)
print(df.to_string(index=False))
