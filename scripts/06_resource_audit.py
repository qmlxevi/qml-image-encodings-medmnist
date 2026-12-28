import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qmed.config import load_config
from qmed.resources import logical_resource_summary
from qmed.experiment import enabled_representations, enabled_ansatze

cfg = load_config(ROOT / "configs/primary.yaml")
rows = []
for rep in enabled_representations(cfg):
    rcfg = cfg["representations"][rep]
    nq = int(rcfg["expected_qubits"])
    for ansatz in enabled_ansatze(cfg):
        layers = int(cfg["ansatz"][ansatz]["layers_by_qubits"][str(nq)])
        rows.append(logical_resource_summary(
            rep, rcfg["kind"], nq, ansatz, layers,
            n_readout=int(cfg["quantum"]["n_readout"]),
        ))

out = Path(cfg["project"]["runs_root"]) / "_resource_audit.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
print(out)
