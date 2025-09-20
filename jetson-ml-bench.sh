# 0) (Recommended) lock power & clocks for consistent timings
sudo nvpmodel -q      # pick a mode, e.g., -m 0 or as per your board
sudo jetson_clocks

# 1) Create venv and install Jetson PyTorch inside it (per your JetPack)
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# (Install Jetson torch/torchvision from NVIDIA's index for your JP)
# pip install torch==<JP-matched> torchvision==<matched> --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v6

# 2) Put models.yml, benchmark_models.py, and the 3 *runner.py adapters in this folder

# 3) Run
python benchmark_models.py --config models.yml --no-venv

# 4) Results
column -s, -t results.csv | less -S
