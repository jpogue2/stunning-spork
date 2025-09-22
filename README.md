## Execution Steps

1. 

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
wget --content-disposition \
  'https://api.ngc.nvidia.com/v2/models/org/nvidia/team/tao/peoplenet/pruned_quantized_decrypted_v2.3.3/files?redirect=true&path=resnet34_peoplenet_int8.onnx' \
  -O .cache_onnx/resnet34_peoplenet_int8.onnx
```

2. 

CPU:
```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

GPU: 
```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

3. 

There are a handful of required steps to get the Google GEMMA license.

1) Get access on Hugging Face (once)

Open the model card: https://huggingface.co/google/gemma-2-2b

Click “Access repository” / accept the license + terms.

Make sure your request is approved (some orgs auto-approve).

2) Log in locally (once per machine)

PowerShell:

```
pip install -U "huggingface_hub>=0.23"
huggingface-cli login
# paste your HF token (from https://huggingface.co/settings/tokens)
huggingface-cli whoami
```

If you prefer env vars instead of an interactive login:

```
$env:HUGGING_FACE_HUB_TOKEN = "<your_token>"
# (Optionally persist via System Properties > Environment Variables)
```

Transformers will automatically use the cached token or the HUGGING_FACE_HUB_TOKEN env var—no code changes required.

4. 

```
python benchmark_models.py --config models.yml --no-venv
```