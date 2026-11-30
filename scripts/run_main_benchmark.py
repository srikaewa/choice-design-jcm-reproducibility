from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from choice_design.experiments import load_config, main_benchmark, write_summary_json
cfg = load_config(ROOT / "config" / "default.yaml")
out = ROOT / "results_strengthened"
main_benchmark(cfg, out)
write_summary_json(cfg, out)
print(out)
