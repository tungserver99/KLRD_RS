# Llama 3.2 E3 FULL

This is a direct full run from the frozen Llama 3.2 E1 geometry and key bank. It trains a fresh LoRA adapter on 10,000 clean-generated `train_gen` responses and uses 1,000 disjoint clean-generated validation responses for minimum-forward-KL checkpoint selection. The historical clean training response limit remains 512 tokens. It does not run an E3 pilot.

The final fingerprint inference is one fresh 1,000-prompt Llama E2 group0 evaluation at 1,024 new tokens. The existing E2 512-token records are checked as read-only cohort/provenance authority and are never used as final observations. The merged student is an ordinary Llama causal LM with its fingerprint in its weights; it receives no key or runtime rotation during student evaluation.

## Server commands

Run or resume the default, no-paid-API flow:

```bash
bash run_llama_e3.sh
```

Run a single phase as a separate server job:

```bash
python main_portable_e3_full.py --profile llama32_3b --mode train
python main_portable_e3_full.py --profile llama32_3b --mode evaluate
python main_portable_e3_full.py --profile llama32_3b --mode arc-c
python main_portable_e3_full.py --profile llama32_3b --mode report
```

To explicitly opt in to paid high-fidelity paraphrase requests, run:

```bash
KLRD_LLAMA_E3_ENABLE_PAID_PARAPHRASE=1 bash run_llama_e3.sh
```

The script uses the current `python` on `PATH`; it does not install packages or select an environment. Install the project's server requirements separately before starting it.

## Outputs and privacy

The default run directory is `runs/llama32_3b/e3/full/run_001/`. Raw prompts, responses, key material, adapters, optimizer state and checkpoints remain under `private/` or `checkpoints/`. Public-facing status files and score tables are under `report/` and `eval1024/scores/`. The report mode is offline and loads no model.

Training resumes from committed optimizer/checkpoint state and generation journals. Final inference outputs are saved by condition and can be resumed. E3 uses only Q=20/50/100/1000 subdivisions of the same fixed 1,000 prompts; groups are disjoint within each Q, nested across Q, and Q=1000 contains one group. No empirical threshold is fitted to clean E3 responses.

This is an LLM ownership fingerprinting study, not distillation attribution. No result is claimed until the user runs the phases on the GPU server and reviews the receipts. The report states incomplete or blocked stages directly.
