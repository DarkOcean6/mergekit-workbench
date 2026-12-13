# Local serving and RunPod

On a Linux pod, use a persistent volume with room for sources, output and temporary files. Install Workbench there using the README. Authenticate with `hf auth login` only when needed. Check the GPU and available space before downloading a model.

```bash
nvidia-smi
df -h .
python3 -m venv .serve
.serve/bin/python -m pip install vllm
export MERGEKIT_VLLM="$PWD/.serve/bin/vllm"
mergekit-host ./my-model --port 8000 --max-model-len 12288 \
  --gpu-memory-utilization 0.95 --dtype bfloat16 --max-num-seqs 1 \
  --language-model-only --save-preset pod.json --gui
```

Select a vLLM build appropriate to the pod driver and GPU. The example settings are starting points. Reduce utilization or context if allocation fails. An installed version may lack specific flags or model architectures. Workbench inspects CLI help, then tests actual startup and authentication. Use `--preset pod.json` to reload options. For the standalone dashboard use `mergekit-ui ./my-model`. Stop a server before changing launch options or comparing models.

From a local terminal, substitute the SSH endpoint supplied by the pod.

```bash
ssh -N -L 8000:127.0.0.1:8000 -L 7860:127.0.0.1:7860 -p YOUR_SSH_PORT root@YOUR_POD_IP
```

Keep this connection open. Use the full dashboard URL printed on the pod with 127.0.0.1 as the hostname. In SillyTavern select an OpenAI-compatible chat endpoint at http://127.0.0.1:8000/v1 and use the key from the Host panel after Ready. CLI-only hosting prints the key upon readiness. The dashboard session token is a different credential. Do not expose either port publicly.

Use Stop task or Ctrl+C in the launch terminal. Closing the tunnel alone leaves remote jobs running. Check GPU usage before terminating the pod. The dashboard routes generation to its own managed server only.
