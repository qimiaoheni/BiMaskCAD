# BiMaskCAD

**BiMaskCAD：基于混合掩码策略的可控CAD生成项目**

BiMaskCAD是一个创新的CAD生成工具，通过混合掩码策略实现跨所有CAD构造层次的可控生成。项目支持两种不同的生成方法，满足不同场景下的需求。

## 安装指南

创建conda环境并安装项目依赖：

```bash
conda env create -f environments.yaml
conda activate bimaskcad
```

## 数据准备

准备训练数据：

```bash
# 下载预处理数据
gdown --id 1so_CCGLIhqGEDQxMoiR--A4CQk4MjuOp

# 转换数据格式
python3 utils/convert.py --in_path ./cad_data/train_deduplicate_s.pkl --out_path ./cad_data/processed_data/train.pkl --circle_type ldru
```

## 方法一：标准因果生成

### 模型训练

使用标准的因果注意力机制进行训练：

**多GPU训练配置：**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --config_file ds_config.yaml finetune.py --run-name llama3_8B --data-path ./cad_data/processed_data --eval-freq 200000 --save-freq 20000 --model-name 8B
```

**单GPU训练配置：**

```bash
CUDA_VISIBLE_DEVICES=0 python3 finetune.py --run-name llama3_8B --data-path ./cad_data/processed_data --eval-freq 200000 --save-freq 20000 --model-name 8B
```

### 生成推理

使用训练好的模型进行CAD生成：

```bash
CUDA_VISIBLE_DEVICES=0 python3 sample.py --model_path ./weights/llama3-cad-merged --num_samples 10 --model_name 8B --data_path ./cad_data/processed_data --mask_type sketch
```

## 方法二：混合掩码策略

### 高级训练配置

使用双向注意力机制增强模型能力：

**集群训练（推荐）：**

```bash
sbatch train.sh
```

**手动启动训练：**

```bash
accelerate launch --multi_gpu --num_processes 8 model_scripts/train_lora.py
```

**模型权重合并：**

训练完成后合并LoRA权重：

```bash
python3 merge.py
```

### 高级推理功能

验证模型效果：

```bash
python3 verify.py
```

编程接口使用：

```python
from model_scripts.llama_bi import LlamaBi
from transformers import AutoTokenizer

# 加载模型
model = LlamaBi.from_pretrained("./weights/llama3-cad-merged")
tokenizer = AutoTokenizer.from_pretrained("./weights/llama3-cad-merged")

# 使用混合注意力生成
prompt = "<L1>body<L2>surface<L3>loop<L4_START>[MASK_L4]<L4_END>"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)
```

## 可视化流程

### 三步可视化管道

**1. 解析CAD对象**

```bash
python3 utils/parser.py --in_path ./generated_outputs --out_path ./cad_objects
```

**2. 格式转换**

```bash
timeout 180 python3 utils/visual_obj.py --data_folder ./cad_objects
```

**3. 图像渲染**

```bash
python3 utils/cad_img.py --input_dir ./cad_objects --output_dir ./rendered_images
```

## 性能评估

评估生成结果的质量：

```bash
# 采样点云数据
python utils/sample_points.py --in_dir ./sample_dir --out_dir pcd

# 运行评估脚本
python utils/eval_cad.py --fake ./sample_dir --real ../data/test_eval
```
