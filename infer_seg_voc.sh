#!/bin/bash

file=./tools/infer_seg_voc.py
inferset=train
crf=false

cpt=/path/to/your/ckpt
python $file --model_path $cpt --infer_set $inferset  --crf_post $crf