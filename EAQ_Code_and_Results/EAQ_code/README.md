# Explanation fidelity under neural network compression

Code and raw measurements for "Explanation Fidelity under Neural Network Compression: Scaling Laws and Explanation Aware Quantization".

## Layout
| Path | Content |
|---|---|
| `code/eaq.py` | quantizer, attribution maps, fidelity metrics, explanation trace, layer probes, allocation by dynamic programming |
| `code/run_vision.py`, `run_eaq.py`, `run_target.py` | ImageNetV2 experiments (ResNet-18/50, DeiT-S, ViT-B/16) |
| `code/run_small.py` | SynthShapes-32 (five trained networks) and CIFAR-10 |
| `code/run_theory.py`, `run_igsteps.py`, `run_highbit.py` | checks of the scaling laws and bounds |
| `code/run_gptq.py`, `run_llm.py`, `run_qual.py` | GPTQ and 8 bit activations, Qwen2.5, qualitative maps and timing |
| `code/make_tables.py`, `make_latex.py`, `make_figs.py` | every table and figure, computed from `results/` |
| `results/` | one row per image and configuration (`*_img.csv`), one row per configuration (`*_conf.csv`) |

## Use
```
pip install -r requirements.txt
cd code
python make_latex.py && python make_figs.py   # tables and figures from the stored measurements
bash run_all.sh                               # everything from scratch, CPU only
```

## Notes
* `run_vision.py` writes its rows for the variant that uses the scaling law at all bit widths under the name `EAQ`; the table scripts rename it `EAQ-law`. The method of the paper (law from 5 bits, measured distortion at 2 to 4 bits) is `EAQ` in the `*_eaq_*.csv` files.
* No value is clamped, smoothed or typed in. A map without variation gets correlation 0 and is flagged in the column `dead`.
* Training on SynthShapes-32 is not bitwise deterministic with several threads; repeated runs change the third decimal.
* This version replaces the scripts of the first submission, whose runtime, bootstrap and ablation outputs were not measurements.
