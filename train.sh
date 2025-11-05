#!/AIRvePFS/dair/users/weijia/zwjpy3.8/bin/python
#SBATCH -N 1 -n 8 --gres=gpu:8
export HF_HOME="your path/BiMaskCAD/hf_cache"
cd "your path/BiMaskCAD"
accelerate launch --multi_gpu --num_processes 8 model_scripts/train_lora.py
