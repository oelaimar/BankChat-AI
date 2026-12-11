# Run vLLM + Gradio on the Vast.ai GPU instance

## 1. SSH into the instance
```bash
ssh -p 18164 root@185.17.198.196
cd "/home/user/BankChat AI"
```

## 2. (First time only) install vLLM's env
```bash
bash scripts/install_vllm.sh
```
Picks the right vLLM/CUDA build for the GPU and creates `.venv-vllm`. Skip if already done.

## 3. Make sure the merged model exists
```bash
ls outputs/merged_model/config.json
```
If missing, run the merge first:
```bash
source .venv/bin/activate
python -c "from src.inference.merge_and_export import merge_and_export; merge_and_export()"
```

## 4. Launch vLLM
```bash
bash scripts/launch_vllm.sh
```
Runs in the background (`nohup`), logs to `outputs/logs/vllm_<timestamp>.log`, PID in `outputs/logs/vllm.pid`. Wait for `Application startup complete.` in the log:
```bash
tail -f outputs/logs/vllm_*.log
```

## 5. Launch Gradio
```bash
bash scripts/launch_gradio.sh
```
Same pattern — background, logs to `outputs/logs/gradio_<timestamp>.log`, PID in `outputs/logs/gradio.pid`. It talks to vLLM at `localhost:8001/v1` by default (same machine, no config needed).

## 6. Reach the UI from your laptop
From your own machine (not the SSH session above):
```bash
ssh -p 18164 -N -f -L 7860:127.0.0.1:7860 root@185.17.198.196
```
Then open **http://localhost:7860** in your browser.

## Stop either service
```bash
kill $(cat outputs/logs/vllm.pid)
kill $(cat outputs/logs/gradio.pid)
```
