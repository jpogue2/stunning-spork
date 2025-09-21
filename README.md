(.venv) PS C:\Users\jppog\Desktop\Projects\stunning-spork> python benchmark_models.py --config models.yml --no-venv
>>
Collecting pyyaml>=6.0
  Downloading PyYAML-6.0.2-cp313-cp313-win_amd64.whl.metadata (2.1 kB)
Downloading PyYAML-6.0.2-cp313-cp313-win_amd64.whl (156 kB)
Installing collected packages: pyyaml
Successfully installed pyyaml-6.0.2
[run] C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
Requirement already satisfied: pip in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (25.2)
Requirement already satisfied: setuptools in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (70.2.0)
Collecting setuptools
  Downloading setuptools-80.9.0-py3-none-any.whl.metadata (6.6 kB)
Collecting wheel
  Downloading wheel-0.45.1-py3-none-any.whl.metadata (2.3 kB)
Downloading setuptools-80.9.0-py3-none-any.whl (1.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.2/1.2 MB 14.5 MB/s  0:00:00
Downloading wheel-0.45.1-py3-none-any.whl (72 kB)
Installing collected packages: wheel, setuptools
  Attempting uninstall: setuptools
    Found existing installation: setuptools 70.2.0
    Uninstalling setuptools-70.2.0:
      Successfully uninstalled setuptools-70.2.0
Successfully installed setuptools-80.9.0 wheel-0.45.1                             
[run] C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Scripts\python.exe -m pip install accelerate>=0.30 einops>=0.7 librosa>=0.10 numpy>=1.26 onnxruntime-gpu>=1.18 opencv-python-headless>=4.8 resampy>=0.4 soundfile>=0.12 timm>=1.0.8 torch>=2.2 transformers>=4.44 ultralytics>=8.3.0
Collecting accelerate>=0.30
  Downloading accelerate-1.10.1-py3-none-any.whl.metadata (19 kB)
Collecting einops>=0.7
  Downloading einops-0.8.1-py3-none-any.whl.metadata (13 kB)
Collecting librosa>=0.10
  Downloading librosa-0.11.0-py3-none-any.whl.metadata (8.7 kB)
Requirement already satisfied: numpy>=1.26 in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (2.1.2)
Collecting onnxruntime-gpu>=1.18
  Downloading onnxruntime_gpu-1.22.0-cp313-cp313-win_amd64.whl.metadata (5.3 kB)
Collecting opencv-python-headless>=4.8
  Downloading opencv_python_headless-4.12.0.88-cp37-abi3-win_amd64.whl.metadata (20 kB)
Collecting resampy>=0.4
  Downloading resampy-0.4.3-py3-none-any.whl.metadata (3.0 kB)
Collecting soundfile>=0.12
  Downloading soundfile-0.13.1-py2.py3-none-win_amd64.whl.metadata (16 kB)
Collecting timm>=1.0.8
  Downloading timm-1.0.19-py3-none-any.whl.metadata (60 kB)
Requirement already satisfied: torch>=2.2 in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (2.8.0+cpu)
Collecting transformers>=4.44
  Downloading transformers-4.56.2-py3-none-any.whl.metadata (40 kB)
Collecting ultralytics>=8.3.0
  Downloading ultralytics-8.3.202-py3-none-any.whl.metadata (37 kB)
Collecting packaging>=20.0 (from accelerate>=0.30)
  Downloading packaging-25.0-py3-none-any.whl.metadata (3.3 kB)
Collecting psutil (from accelerate>=0.30)
  Downloading psutil-7.1.0-cp37-abi3-win_amd64.whl.metadata (23 kB)
Requirement already satisfied: pyyaml in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from accelerate>=0.30) (6.0.2)
Collecting huggingface_hub>=0.21.0 (from accelerate>=0.30)
  Downloading huggingface_hub-0.35.0-py3-none-any.whl.metadata (14 kB)
Collecting safetensors>=0.4.3 (from accelerate>=0.30)
  Downloading safetensors-0.6.2-cp38-abi3-win_amd64.whl.metadata (4.1 kB)
Collecting audioread>=2.1.9 (from librosa>=0.10)
  Downloading audioread-3.0.1-py3-none-any.whl.metadata (8.4 kB)
Collecting numba>=0.51.0 (from librosa>=0.10)
  Downloading numba-0.62.0-cp313-cp313-win_amd64.whl.metadata (2.9 kB)
Collecting scipy>=1.6.0 (from librosa>=0.10)
  Downloading scipy-1.16.2-cp313-cp313-win_amd64.whl.metadata (60 kB)
Collecting scikit-learn>=1.1.0 (from librosa>=0.10)
  Downloading scikit_learn-1.7.2-cp313-cp313-win_amd64.whl.metadata (11 kB)
Collecting joblib>=1.0 (from librosa>=0.10)
  Downloading joblib-1.5.2-py3-none-any.whl.metadata (5.6 kB)
Collecting decorator>=4.3.0 (from librosa>=0.10)
  Downloading decorator-5.2.1-py3-none-any.whl.metadata (3.9 kB)
Collecting pooch>=1.1 (from librosa>=0.10)
  Downloading pooch-1.8.2-py3-none-any.whl.metadata (10 kB)
Collecting soxr>=0.3.2 (from librosa>=0.10)
  Downloading soxr-1.0.0-cp312-abi3-win_amd64.whl.metadata (5.6 kB)
Requirement already satisfied: typing_extensions>=4.1.1 in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from librosa>=0.10) (4.12.2)     
Collecting lazy_loader>=0.1 (from librosa>=0.10)
  Downloading lazy_loader-0.4-py3-none-any.whl.metadata (7.6 kB)
Collecting msgpack>=1.0 (from librosa>=0.10)
  Downloading msgpack-1.1.1-cp313-cp313-win_amd64.whl.metadata (8.6 kB)
Collecting standard-aifc (from librosa>=0.10)
  Downloading standard_aifc-3.13.0-py3-none-any.whl.metadata (969 bytes)
Collecting standard-sunau (from librosa>=0.10)
  Downloading standard_sunau-3.13.0-py3-none-any.whl.metadata (914 bytes)
Collecting coloredlogs (from onnxruntime-gpu>=1.18)
  Downloading coloredlogs-15.0.1-py2.py3-none-any.whl.metadata (12 kB)
Collecting flatbuffers (from onnxruntime-gpu>=1.18)
  Downloading flatbuffers-25.2.10-py2.py3-none-any.whl.metadata (875 bytes)
Collecting protobuf (from onnxruntime-gpu>=1.18)
  Downloading protobuf-6.32.1-cp310-abi3-win_amd64.whl.metadata (593 bytes)
Requirement already satisfied: sympy in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from onnxruntime-gpu>=1.18) (1.13.3)
Collecting cffi>=1.0 (from soundfile>=0.12)
  Downloading cffi-2.0.0-cp313-cp313-win_amd64.whl.metadata (2.6 kB)
Requirement already satisfied: torchvision in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from timm>=1.0.8) (0.23.0+cpu)
Requirement already satisfied: filelock in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from torch>=2.2) (3.13.1)
Requirement already satisfied: networkx in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from torch>=2.2) (3.3)
Requirement already satisfied: jinja2 in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from torch>=2.2) (3.1.4)
Requirement already satisfied: fsspec in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from torch>=2.2) (2024.6.1)
Requirement already satisfied: setuptools in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from torch>=2.2) (80.9.0)
Collecting regex!=2019.12.17 (from transformers>=4.44)
  Downloading regex-2025.9.18-cp313-cp313-win_amd64.whl.metadata (41 kB)
Collecting requests (from transformers>=4.44)
  Downloading requests-2.32.5-py3-none-any.whl.metadata (4.9 kB)
Collecting tokenizers<=0.23.0,>=0.22.0 (from transformers>=4.44)
  Downloading tokenizers-0.22.1-cp39-abi3-win_amd64.whl.metadata (6.9 kB)
Collecting tqdm>=4.27 (from transformers>=4.44)
  Downloading tqdm-4.67.1-py3-none-any.whl.metadata (57 kB)
Collecting matplotlib>=3.3.0 (from ultralytics>=8.3.0)
  Downloading matplotlib-3.10.6-cp313-cp313-win_amd64.whl.metadata (11 kB)
Collecting opencv-python>=4.6.0 (from ultralytics>=8.3.0)
  Downloading opencv_python-4.12.0.88-cp37-abi3-win_amd64.whl.metadata (19 kB)
Requirement already satisfied: pillow>=7.1.2 in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from ultralytics>=8.3.0) (11.0.0)
Collecting polars (from ultralytics>=8.3.0)
  Downloading polars-1.33.1-cp39-abi3-win_amd64.whl.metadata (15 kB)
Collecting ultralytics-thop>=2.0.0 (from ultralytics>=8.3.0)
  Downloading ultralytics_thop-2.0.17-py3-none-any.whl.metadata (14 kB)
Collecting pycparser (from cffi>=1.0->soundfile>=0.12)
  Downloading pycparser-2.23-py3-none-any.whl.metadata (993 bytes)
Collecting contourpy>=1.0.1 (from matplotlib>=3.3.0->ultralytics>=8.3.0)
  Downloading contourpy-1.3.3-cp313-cp313-win_amd64.whl.metadata (5.5 kB)
Collecting cycler>=0.10 (from matplotlib>=3.3.0->ultralytics>=8.3.0)
  Downloading cycler-0.12.1-py3-none-any.whl.metadata (3.8 kB)
Collecting fonttools>=4.22.0 (from matplotlib>=3.3.0->ultralytics>=8.3.0)
  Downloading fonttools-4.60.0-cp313-cp313-win_amd64.whl.metadata (113 kB)
Collecting kiwisolver>=1.3.1 (from matplotlib>=3.3.0->ultralytics>=8.3.0)
  Downloading kiwisolver-1.4.9-cp313-cp313-win_amd64.whl.metadata (6.4 kB)
Collecting pyparsing>=2.3.1 (from matplotlib>=3.3.0->ultralytics>=8.3.0)
  Downloading pyparsing-3.2.4-py3-none-any.whl.metadata (5.0 kB)
Collecting python-dateutil>=2.7 (from matplotlib>=3.3.0->ultralytics>=8.3.0)
  Downloading python_dateutil-2.9.0.post0-py2.py3-none-any.whl.metadata (8.4 kB)
Collecting llvmlite<0.46,>=0.45.0dev0 (from numba>=0.51.0->librosa>=0.10)
  Downloading llvmlite-0.45.0-cp313-cp313-win_amd64.whl.metadata (5.0 kB)
Collecting platformdirs>=2.5.0 (from pooch>=1.1->librosa>=0.10)
  Downloading platformdirs-4.4.0-py3-none-any.whl.metadata (12 kB)
Collecting six>=1.5 (from python-dateutil>=2.7->matplotlib>=3.3.0->ultralytics>=8.3.0)
  Downloading six-1.17.0-py2.py3-none-any.whl.metadata (1.7 kB)
Collecting charset_normalizer<4,>=2 (from requests->transformers>=4.44)
  Downloading charset_normalizer-3.4.3-cp313-cp313-win_amd64.whl.metadata (37 kB)
Collecting idna<4,>=2.5 (from requests->transformers>=4.44)
  Downloading idna-3.10-py3-none-any.whl.metadata (10 kB)
Collecting urllib3<3,>=1.21.1 (from requests->transformers>=4.44)
  Downloading urllib3-2.5.0-py3-none-any.whl.metadata (6.5 kB)
Collecting certifi>=2017.4.17 (from requests->transformers>=4.44)
  Downloading certifi-2025.8.3-py3-none-any.whl.metadata (2.4 kB)
Collecting threadpoolctl>=3.1.0 (from scikit-learn>=1.1.0->librosa>=0.10)
  Downloading threadpoolctl-3.6.0-py3-none-any.whl.metadata (13 kB)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from sympy->onnxruntime-gpu>=1.18) (1.3.0)
Collecting colorama (from tqdm>=4.27->transformers>=4.44)
  Downloading colorama-0.4.6-py2.py3-none-any.whl.metadata (17 kB)
Collecting humanfriendly>=9.1 (from coloredlogs->onnxruntime-gpu>=1.18)
  Downloading humanfriendly-10.0-py2.py3-none-any.whl.metadata (9.2 kB)
Collecting pyreadline3 (from humanfriendly>=9.1->coloredlogs->onnxruntime-gpu>=1.18)
  Downloading pyreadline3-3.5.4-py3-none-any.whl.metadata (4.7 kB)
Requirement already satisfied: MarkupSafe>=2.0 in c:\users\jppog\desktop\projects\stunning-spork\.venv\lib\site-packages (from jinja2->torch>=2.2) (2.1.5)
Collecting standard-chunk (from standard-aifc->librosa>=0.10)
  Downloading standard_chunk-3.13.0-py3-none-any.whl.metadata (860 bytes)
Collecting audioop-lts (from standard-aifc->librosa>=0.10)
  Downloading audioop_lts-0.2.2-cp313-abi3-win_amd64.whl.metadata (2.0 kB)
Downloading accelerate-1.10.1-py3-none-any.whl (374 kB)
Downloading einops-0.8.1-py3-none-any.whl (64 kB)
Downloading librosa-0.11.0-py3-none-any.whl (260 kB)
Downloading onnxruntime_gpu-1.22.0-cp313-cp313-win_amd64.whl (214.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 214.9/214.9 MB 32.5 MB/s  0:00:06     
Downloading opencv_python_headless-4.12.0.88-cp37-abi3-win_amd64.whl (38.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 38.9/38.9 MB 43.2 MB/s  0:00:00       
Downloading resampy-0.4.3-py3-none-any.whl (3.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 3.1/3.1 MB 9.7 MB/s  0:00:00
Downloading soundfile-0.13.1-py2.py3-none-win_amd64.whl (1.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.0/1.0 MB 21.2 MB/s  0:00:00
Downloading timm-1.0.19-py3-none-any.whl (2.5 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.5/2.5 MB 52.0 MB/s  0:00:00
Downloading transformers-4.56.2-py3-none-any.whl (11.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 11.6/11.6 MB 50.5 MB/s  0:00:00       
Downloading huggingface_hub-0.35.0-py3-none-any.whl (563 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 563.4/563.4 kB 24.2 MB/s  0:00:00     
Downloading tokenizers-0.22.1-cp39-abi3-win_amd64.whl (2.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.7/2.7 MB 15.6 MB/s  0:00:00
Downloading ultralytics-8.3.202-py3-none-any.whl (1.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.1/1.1 MB 29.5 MB/s  0:00:00
Downloading audioread-3.0.1-py3-none-any.whl (23 kB)
Downloading cffi-2.0.0-cp313-cp313-win_amd64.whl (183 kB)
Downloading decorator-5.2.1-py3-none-any.whl (9.2 kB)
Downloading joblib-1.5.2-py3-none-any.whl (308 kB)
Downloading lazy_loader-0.4-py3-none-any.whl (12 kB)
Downloading matplotlib-3.10.6-cp313-cp313-win_amd64.whl (8.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.1/8.1 MB 61.0 MB/s  0:00:00
Downloading contourpy-1.3.3-cp313-cp313-win_amd64.whl (226 kB)
Downloading cycler-0.12.1-py3-none-any.whl (8.3 kB)
Downloading fonttools-4.60.0-cp313-cp313-win_amd64.whl (2.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.3/2.3 MB 17.7 MB/s  0:00:00
Downloading kiwisolver-1.4.9-cp313-cp313-win_amd64.whl (73 kB)
Downloading msgpack-1.1.1-cp313-cp313-win_amd64.whl (72 kB)
Downloading numba-0.62.0-cp313-cp313-win_amd64.whl (2.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.7/2.7 MB 44.1 MB/s  0:00:00
Downloading llvmlite-0.45.0-cp313-cp313-win_amd64.whl (37.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 37.9/37.9 MB 26.8 MB/s  0:00:01       
Downloading opencv_python-4.12.0.88-cp37-abi3-win_amd64.whl (39.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.0/39.0 MB 27.6 MB/s  0:00:01       
Downloading packaging-25.0-py3-none-any.whl (66 kB)
Downloading pooch-1.8.2-py3-none-any.whl (64 kB)
Downloading platformdirs-4.4.0-py3-none-any.whl (18 kB)
Downloading pyparsing-3.2.4-py3-none-any.whl (113 kB)
Downloading python_dateutil-2.9.0.post0-py2.py3-none-any.whl (229 kB)
Downloading regex-2025.9.18-cp313-cp313-win_amd64.whl (275 kB)
Downloading requests-2.32.5-py3-none-any.whl (64 kB)
Downloading charset_normalizer-3.4.3-cp313-cp313-win_amd64.whl (107 kB)
Downloading idna-3.10-py3-none-any.whl (70 kB)
Downloading urllib3-2.5.0-py3-none-any.whl (129 kB)
Downloading certifi-2025.8.3-py3-none-any.whl (161 kB)
Downloading safetensors-0.6.2-cp38-abi3-win_amd64.whl (320 kB)
Downloading scikit_learn-1.7.2-cp313-cp313-win_amd64.whl (8.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.7/8.7 MB 20.1 MB/s  0:00:00
Downloading scipy-1.16.2-cp313-cp313-win_amd64.whl (38.5 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 38.5/38.5 MB 20.6 MB/s  0:00:01       
Downloading colorama-0.4.6-py2.py3-none-any.whl (25 kB)
Downloading coloredlogs-15.0.1-py2.py3-none-any.whl (46 kB)
Downloading humanfriendly-10.0-py2.py3-none-any.whl (86 kB)
Downloading colorama-0.4.6-py2.py3-none-any.whl (25 kB)
Downloading coloredlogs-15.0.1-py2.py3-none-any.whl (46 kB)
Downloading colorama-0.4.6-py2.py3-none-any.whl (25 kB)
Downloading coloredlogs-15.0.1-py2.py3-none-any.whl (46 kB)
Downloading colorama-0.4.6-py2.py3-none-any.whl (25 kB)
Downloading colorama-0.4.6-py2.py3-none-any.whl (25 kB)
Downloading coloredlogs-15.0.1-py2.py3-none-any.whl (46 kB)
Downloading humanfriendly-10.0-py2.py3-none-any.whl (86 kB)
Downloading humanfriendly-10.0-py2.py3-none-any.whl (86 kB)
Downloading flatbuffers-25.2.10-py2.py3-none-any.whl (30 kB)
Downloading polars-1.33.1-cp39-abi3-win_amd64.whl (39.5 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.5/39.5 MB 51.4 MB/s  0:00:00
Downloading protobuf-6.32.1-cp310-abi3-win_amd64.whl (435 kB)
Downloading psutil-7.1.0-cp37-abi3-win_amd64.whl (247 kB)
Downloading pycparser-2.23-py3-none-any.whl (118 kB)
Downloading pyreadline3-3.5.4-py3-none-any.whl (83 kB)
Downloading standard_aifc-3.13.0-py3-none-any.whl (10 kB)
Downloading audioop_lts-0.2.2-cp313-abi3-win_amd64.whl (30 kB)
Downloading standard_chunk-3.13.0-py3-none-any.whl (4.9 kB)
Downloading standard_sunau-3.13.0-py3-none-any.whl (7.4 kB)
Installing collected packages: standard-chunk, flatbuffers, urllib3, threadpoolctl, soxr, six, scipy, safetensors, regex, pyreadline3, pyparsing, pycparser, psutil, protobuf, polars, platformdirs, packaging, opencv-python-headless, opencv-python, msgpack, llvmlite, kiwisolver, joblib, idna, fonttools, einops, decorator, cycler, contourpy, colorama, charset_normalizer, certifi, audioread, audioop-lts, tqdm, standard-sunau, standard-aifc, scikit-learn, requests, python-dateutil, numba, lazy_loader, humanfriendly, cffi, ultralytics-thop, soundfile, resampy, pooch, matplotlib, huggingface_hub, coloredlogs, ultralytics, tokenizers, timm, onnxruntime-gpu, librosa, accelerate, transformers
Successfully installed accelerate-1.10.1 audioop-lts-0.2.2 audioread-3.0.1 certifi-2025.8.3 cffi-2.0.0 charset_normalizer-3.4.3 colorama-0.4.6 coloredlogs-15.0.1 contourpy-1.3.3 cycler-0.12.1 decorator-5.2.1 einops-0.8.1 flatbuffers-25.2.10 fonttools-4.60.0 huggingface_hub-0.35.0 humanfriendly-10.0 idna-3.10 joblib-1.5.2 kiwisolver-1.4.9 lazy_loader-0.4 librosa-0.11.0 llvmlite-0.45.0 matplotlib-3.10.6 msgpack-1.1.1 numba-0.62.0 onnxruntime-gpu-1.22.0 opencv-python-4.12.0.88 opencv-python-headless-4.12.0.88 packaging-25.0 platformdirs-4.4.0 polars-1.33.1 pooch-1.8.2 protobuf-6.32.1 psutil-7.1.0 pycparser-2.23 pyparsing-3.2.4 pyreadline3-3.5.4 python-dateutil-2.9.0.post0 regex-2025.9.18 requests-2.32.5 resampy-0.4.3 safetensors-0.6.2 scikit-learn-1.7.2 scipy-1.16.2 six-1.17.0 soundfile-0.13.1 soxr-1.0.0 standard-aifc-3.13.0 standard-chunk-3.13.0 standard-sunau-3.13.0 threadpoolctl-3.6.0 timm-1.0.19 tokenizers-0.22.1 tqdm-4.67.1 transformers-4.56.2 ultralytics-8.3.202 ultralytics-thop-2.0.17 urllib3-2.5.0
[info] Jetson version check skipped (not Linux)

=== Benchmarking: YOLOv8n (Ultralytics, PyTorch) (ultralytics_yolo) ===
Creating new Ultralytics Settings v0.0.6 file  
View Ultralytics Settings with 'yolo settings' or at 'C:\Users\jppog\AppData\Roaming\Ultralytics\settings.json'
Update Settings with 'yolo settings key=value', i.e. 'yolo settings runs_dir=path/to/dir'. For help see https://docs.ultralytics.com/quickstart/#ultralytics-settings.
Downloading https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt to 'yolov8n.pt': 100% ━━━━━━━━━━━━ 6.2MB 19.0MB/s 0.3s
[error] YOLOv8n (Ultralytics, PyTorch): too many values to unpack (expected 3)

=== Benchmarking: DINOv2 ViT-S (feature extraction) (dinov2_features) ===
Downloading: "https://github.com/facebookresearch/dinov2/zipball/main" to C:\Users\jppog/.cache\torch\hub\main.zip
C:\Users\jppog/.cache\torch\hub\facebookresearch_dinov2_main\dinov2\layers\swiglu_ffn.py:51: UserWarning: xFormers is not available (SwiGLU)
  warnings.warn("xFormers is not available (SwiGLU)")
C:\Users\jppog/.cache\torch\hub\facebookresearch_dinov2_main\dinov2\layers\attention.py:33: UserWarning: xFormers is not available (Attention)
  warnings.warn("xFormers is not available (Attention)")
C:\Users\jppog/.cache\torch\hub\facebookresearch_dinov2_main\dinov2\layers\block.py:40: UserWarning: xFormers is not available (Block)
  warnings.warn("xFormers is not available (Block)")
Downloading: "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth" to C:\Users\jppog/.cache\torch\hub\checkpoints\dinov2_vits14_pretrain.pth
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 84.2M/84.2M [00:01<00:00, 54.7MB/s]
[result] {'name': 'DINOv2 ViT-S (feature extraction)', 'framework': 'PyTorch+DINOv2', 'device': 'cpu', 'precision': 'fp32', 'batch_size': 2, 'seq_len': None, 'image_size': 518, 'warmup_runs': 5, 'timed_runs': 20, 'total_s': 8.701203, 'per_run_ms': 435.06}

=== Benchmarking: NVIDIA PeopleNet (ONNXRuntime + TensorRT EP) (onnx_trt) ===
[onnx] downloading https://developer.download.nvidia.com/tao/retail/peoplenet/peoplenet.onnx
[error] NVIDIA PeopleNet (ONNXRuntime + TensorRT EP): HTTP Error 404: Not Found

=== Benchmarking: Whisper-small (Transformers ASR) (hf_asr) ===
config.json: 1.97kB [00:00, 13.4MB/s]
C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\jppog\.cache\huggingface\hub\models--openai--whisper-small. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
`torch_dtype` is deprecated! Use `dtype` instead!
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
model.safetensors: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 967M/967M [00:23<00:00, 41.2MB/s]
generation_config.json: 3.87kB [00:00, 19.2MB/s]
tokenizer_config.json: 283kB [00:00, 272MB/s]
vocab.json: 836kB [00:00, 11.1MB/s]
tokenizer.json: 2.48MB [00:00, 72.1MB/s]
merges.txt: 494kB [00:00, 138MB/s]
normalizer.json: 52.7kB [00:00, 66.6MB/s]
added_tokens.json: 34.6kB [00:00, 88.3MB/s]
special_tokens_map.json: 2.19kB [00:00, 15.2MB/s]
preprocessor_config.json: 185kB [00:00, 269MB/s]
Device set to use cpu
`return_token_timestamps` is deprecated for WhisperFeatureExtractor and will be removed in Transformers v5. Use `return_attention_mask` instead, as the number of frames can be inferred from it.
Using custom `forced_decoder_ids` from the (generation) config. This is deprecated in favor of the `task` and `language` flags/config options.
Transcription using a multilingual Whisper will default to language detection followed by transcription instead of translation to English. This might be a breaking change for your use case. If you want to instead always translate your audio to English, make sure to pass `language='en'`. See https://github.com/huggingface/transformers/pull/28687 for more details.
[result] {'name': 'Whisper-small (Transformers ASR)', 'framework': 'Transformers ASR', 'device': 'cpu', 'precision': 'fp16', 'batch_size': 1, 'seq_len': None, 'image_size': None, 'warmup_runs': 5, 'timed_runs': 20, 'total_s': 32.642035, 'per_run_ms': 1632.102}

=== Benchmarking: Parakeet-TDT 0.6B v2 (NeMo ASR) (hf_asr) ===
[error] Parakeet-TDT 0.6B v2 (NeMo ASR): Could not load model nvidia/parakeet-tdt-0.6b-v2 with any of the following classes: (<class 'transformers.models.auto.modeling_auto.AutoModelForCTC'>, <class 'transformers.models.auto.modeling_auto.AutoModelForSpeechSeq2Seq'>). See the original errors:

while loading with AutoModelForCTC, an error is thrown:
Traceback (most recent call last):
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\pipelines\base.py", line 293, in infer_framework_load_model
    model = model_class.from_pretrained(model, **kwargs)
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\models\auto\auto_factory.py", line 607, in from_pretrained
    raise ValueError(
    ...<2 lines>...
    )
ValueError: Unrecognized configuration class <class 'transformers.models.dia.configuration_dia.DiaConfig'> for this kind of AutoModel: AutoModelForCTC.
Model type should be one of Data2VecAudioConfig, HubertConfig, MCTCTConfig, SEWConfig, SEWDConfig, UniSpeechConfig, UniSpeechSatConfig, Wav2Vec2Config, Wav2Vec2BertConfig, Wav2Vec2ConformerConfig, WavLMConfig.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\pipelines\base.py", line 311, in infer_framework_load_model
    model = model_class.from_pretrained(model, **fp32_kwargs)
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\models\auto\auto_factory.py", line 607, in from_pretrained
    raise ValueError(
    ...<2 lines>...
    )
ValueError: Unrecognized configuration class <class 'transformers.models.dia.configuration_dia.DiaConfig'> for this kind of AutoModel: AutoModelForCTC.
Model type should be one of Data2VecAudioConfig, HubertConfig, MCTCTConfig, SEWConfig, SEWDConfig, UniSpeechConfig, UniSpeechSatConfig, Wav2Vec2Config, Wav2Vec2BertConfig, Wav2Vec2ConformerConfig, WavLMConfig.

while loading with AutoModelForSpeechSeq2Seq, an error is thrown:
Traceback (most recent call last):
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\pipelines\base.py", line 293, in infer_framework_load_model
    model = model_class.from_pretrained(model, **kwargs)
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\models\auto\auto_factory.py", line 604, in from_pretrained
    return model_class.from_pretrained(
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~^
        pretrained_model_name_or_path, *model_args, config=config, **hub_kwargs, **kwargs
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\modeling_utils.py", line 288, in _wrapper
    return func(*args, **kwargs)
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\modeling_utils.py", line 5030, in from_pretrained
    checkpoint_files, sharded_metadata = _get_resolved_checkpoint_files(
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^
        pretrained_model_name_or_path=pretrained_model_name_or_path,
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    ...<15 lines>...
        transformers_explicit_filename=transformers_explicit_filename,
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\modeling_utils.py", line 1256, in _get_resolved_checkpoint_files
    raise OSError(
    ...<3 lines>...
    )
OSError: nvidia/parakeet-tdt-0.6b-v2 does not appear to have a file named pytorch_model.bin, model.safetensors, tf_model.h5, model.ckpt or flax_model.msgpack.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\pipelines\base.py", line 311, in infer_framework_load_model
    model = model_class.from_pretrained(model, **fp32_kwargs)
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\models\auto\auto_factory.py", line 604, in from_pretrained
    return model_class.from_pretrained(
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~^
        pretrained_model_name_or_path, *model_args, config=config, **hub_kwargs, **kwargs
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\modeling_utils.py", line 288, in _wrapper
    return func(*args, **kwargs)
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\modeling_utils.py", line 5030, in from_pretrained
    checkpoint_files, sharded_metadata = _get_resolved_checkpoint_files(
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^
        pretrained_model_name_or_path=pretrained_model_name_or_path,
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    ...<15 lines>...
        transformers_explicit_filename=transformers_explicit_filename,
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\transformers\modeling_utils.py", line 1256, in _get_resolved_checkpoint_files
    raise OSError(
    ...<3 lines>...
    )
OSError: nvidia/parakeet-tdt-0.6b-v2 does not appear to have a file named pytorch_model.bin, model.safetensors, tf_model.h5, model.ckpt or flax_model.msgpack.




=== Benchmarking: Gemma 2 (2B Instruct) (hf_llm) ===
[error] Gemma 2 (2B Instruct): You are trying to access a gated repo.
Make sure to have access to it at https://huggingface.co/google/gemma-2-2b.
401 Client Error. (Request ID: Root=1-68cf5c0d-57911bf75bccde865712cf74;5babd8ea-a235-4704-b407-2f572d74dfb7)

Cannot access gated repo for url https://huggingface.co/google/gemma-2-2b/resolve/main/config.json.
Access to model google/gemma-2-2b is restricted. You must have access to it and be authenticated to access it. Please log in.

=== Benchmarking: TinyLlama 1.1B Chat (hf_llm) ===
tokenizer_config.json: 1.29kB [00:00, 5.42MB/s]
C:\Users\jppog\Desktop\Projects\stunning-spork\.venv\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\jppog\.cache\huggingface\hub\models--TinyLlama--TinyLlama-1.1B-Chat-v1.0. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
tokenizer.model: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 500k/500k [00:00<00:00, 27.4MB/s]
tokenizer.json: 1.84MB [00:00, 147MB/s]
special_tokens_map.json: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 551/551 [00:00<00:00, 3.81MB/s]
config.json: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 608/608 [00:00<00:00, 5.02MB/s]
`torch_dtype` is deprecated! Use `dtype` instead!
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
model.safetensors: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2.20G/2.20G [01:10<00:00, 31.0MB/s]
generation_config.json: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 124/124 [00:00<00:00, 1.63MB/s]
[result] {'name': 'TinyLlama 1.1B Chat', 'framework': 'Transformers LLM', 'device': 'cpu', 'precision': 'fp16', 'batch_size': 1, 'seq_len': 256, 'image_size': None, 'warmup_runs': 5, 'timed_runs': 20, 'total_s': 10.450734, 'per_run_ms': 522.537}

=== Benchmarking: VoxCPM 0.5B (TTS) (external_tts) ===
[result] {'name': 'VoxCPM 0.5B (TTS)', 'framework': 'External TTS', 'device': 'cpu', 'precision': 'fp32', 'batch_size': 1, 'seq_len': None, 'image_size': None, 'warmup_runs': 5, 'timed_runs': 20, 'total_s': 0.000527, 'per_run_ms': 0.026}

=== Benchmarking: Chatterbox (TTS) (external_tts) ===
[result] {'name': 'Chatterbox (TTS)', 'framework': 'External TTS', 'device': 'cpu', 'precision': 'fp32', 'batch_size': 1, 'seq_len': None, 'image_size': None, 'warmup_runs': 5, 'timed_runs': 20, 'total_s': 0.000275, 'per_run_ms': 0.014}

=== Benchmarking: VibeVoice 1.5B (TTS) (external_tts) ===
[result] {'name': 'VibeVoice 1.5B (TTS)', 'framework': 'External TTS', 'device': 'cpu', 'precision': 'fp32', 'batch_size': 1, 'seq_len': None, 'image_size': None, 'warmup_runs': 5, 'timed_runs': 20, 'total_s': 0.000434, 'per_run_ms': 0.022}

[done] Wrote results to results.csv