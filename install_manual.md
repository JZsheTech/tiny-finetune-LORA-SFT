
conda环境准备
```
conda create -n finetunellmDemo python=3.10
pip install torch==2.6.0   --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

# finetune运行
python  finetune_tiny_demo.py
