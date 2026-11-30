# Boundary-AS

Code for **Reliability-oriented network dismantling with community-boundary-aware multi-stage adaptation**.

## Linux

Run from this directory, using a Python 3.13 environment:

```bash
python -m pip install -r requirements.txt
python -B build_native.py
python -B run.py --input datasets/water_bakryun.txt --workers 16 --outdir results/bakryun --plot
```

## Repeated experiments and end-to-end timing

```bash
python -B run_experiments.py --workers 16 --repeats 3 --datasets water_bakryun --outdir results/bakryun_r3
```
