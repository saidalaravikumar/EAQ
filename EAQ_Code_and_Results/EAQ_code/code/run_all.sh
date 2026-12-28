#!/bin/bash
# Full reproduction on a CPU (about 10 hours on two cores). Run from code/.
set -e
mkdir -p ../data/inv2 ../data/cifar ../results ../tables ../figs
[ -d ../data/inv2/imagenetv2-matched-frequency-format-val ] || { curl -L -o /tmp/inv2.tar https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz; tar xf /tmp/inv2.tar -C ../data/inv2; }
[ -d ../data/cifar/cifar-10-batches-py ] || curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz | tar xz -C ../data/cifar
python -c "from huggingface_hub import snapshot_download as s; s('Salesforce/wikitext', repo_type='dataset', allow_patterns=['wikitext-2-raw-v1/*'])"
for m in ResNet-18 ResNet-50 DeiT-S ViT-B; do python run_vision.py $m; python run_eaq.py $m; done
for m in ViT-B ResNet-50; do python run_target.py $m; done
python run_small.py; python run_theory.py; python run_igsteps.py; python run_highbit.py
python run_gptq.py DeiT-S
python run_llm.py Qwen/Qwen2.5-0.5B; python run_llm.py Qwen/Qwen2.5-1.5B
python run_qual.py
python make_latex.py; python make_figs.py
