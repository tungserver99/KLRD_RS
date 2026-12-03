# Codex task: Port Qwen E3 FINAL results to Llama 3.2 — FULL 10k/1k, 1024-only evaluation

**Repository:** https://github.com/tungserver99/KLRD_RS  
**Audited HEAD:** `c220b67e4b0c8132875c7f514deced5704268fd2` (2026-11-07). Recheck working-tree/current HEAD before editing.  
**Model:** `meta-llama/Llama-3.2-3B-Instruct`  
**Research goal:** LLM model-ownership fingerprinting; implant the already-frozen E1 rotation fingerprint into the model's ordinary weights with LoRA and verify the merged model. **This is not a distillation-tracing study.**

## 0. Precisely what is requested — NO experiments beyond final results

**Implement a standalone, direct E3 FULL run for Llama, without E3 pilot and without a 512-token evaluation.** Reproduce the **final substantive results** of the historical Qwen E3, using the same methodology, on Llama:

1. **FULL training:** from clean pinned Llama, a *fresh* LoRA, **10,000 clean-generated train + 1,000 clean-generated validation** responses, **2 epochs**; choose checkpoint using **minimum held-out validation forward KL**; merge and export an ordinary `LlamaForCausalLM`.
2. **FINAL fingerprint evaluation at `max_new_tokens=1024` ONLY:** fresh clean Llama, exact rotated teacher key0, ordinary merged full student; exactly **1,000 fixed Llama E2 group0 prompts** per condition; original-text TPR/FPR, wrong-key specificity, cosine/p-values and query budgets.
3. **FINAL ARC-Challenge:** same native answer-choice loglikelihood protocol as Qwen, on **clean / exact teacher / full student** (not a pilot student).
4. **FINAL high-fidelity paraphrase at 1024 ONLY:** **400 predeclared Llama group0 IDs × 3 conditions** (clean, exact teacher, full student), original vs paraphrased fingerprint verification, unchanged Qwen E2B high-fidelity prompt/API protocol.
5. **FINAL reporting:** training/validation-KL; 1024 fingerprint; 1024 paraphrase robustness; ARC-C; generation-quality/length/EOS/truncation/throughput diagnostics and limitations. Export public-safe summary/tables, retaining private originals and key data privately.

**REMOVE completely for Llama E3:** E3 pilot 2k/200, pilot-vs-full ablation, E3 evaluation/generation/scoring at 512, 512-vs-1024 comparison, interim 512 tables, additional hyperparameter sweeps, new E1/E2 reruns, extra calibration, key-search or optimizing fingerprint strength using final E3 TPR. Do not implement these as hidden prerequisite stages to generate familiar Qwen tables. If old Qwen reporting assumes six tables, let the Llama report contain only relevant final tables; do **not** fill missing 512/pilot tables with placeholder experimental results.

**Important distinction:** the historical Qwen **training-context generation** used `max_new_tokens=512`. Preserve this **one fixed training input policy** for scientific comparison and memory behavior (it is **not** an E3 512-token evaluation); do not run a training-length comparison. **All final fingerprint/utility/paraphrase inference uses 1024.** If an existing code path conflates training response length with evaluation length, separate the two configuration fields without changing the Qwen defaults. Do not silently change training to 1024 and thereby alter the original Qwen training protocol.

## 1. Code to read and reuse, not rebuild

At the current repository HEAD, inspect these specific source contracts before modifying:

- **Qwen E3 kernel:** `klrd_rs/e3/{teacher,train,config,data,generation,provenance,evaluate,report}.py`.
- **Qwen final stages:** `klrd_rs/e3full/{common,evaluation,teacher,arc,paraphrase,report}.py`; `main_exp3_full.py`; `run_experiment3.sh`; `README_EXPERIMENT3_FULL.md`.
- **Llama E1/E2:** `klrd_rs/portable/{profile,frozen,hf_backbone,e1,e2,vllm_adapter,vllm_llama}.py`, `configs/model_profiles/llama32_3b.yaml`, `run_llama_e1_e2.py` and its pipeline resume state.
- **Mathematics/text:** `klrd_rs/readout.py`, `klrd_rs/data.py`, `klrd_rs/e2/verifier.py`, `klrd_rs/e2/analysis.py`.
- **Original ARC/paraphrase protocols:** `klrd_rs/e3full/arc.py`, `klrd_rs/e2b/{protocol,transport}.py`, existing `klrd_arc` harness; **reuse the exact high-fidelity prompt and pinned API model**.

**Keep one shared training kernel.** Do not duplicate `e3/train.py` into a Llama-specific training implementation. Prefer adding small portable adapters and explicitly dispatched model-aware checks. **Do not alter Qwen E3 entrypoints, defaults, existing run identities, frozen artifacts, caches, reports, or resume behavior.**

## 2. Input authority: exact Llama frozen E1 and E2 group0

### E1 (read-only)

Read the **completed portable Llama** E1 receipt using `klrd_rs/portable/frozen.py::load_frozen_e1`, with model-profile validation and SHA256 checks. Default currently known E1 is `runs/llama32_3b/e1/run_002/`, but validate the actual supplied path.

Use exactly its: pinned model/tokenizer revisions, final-normalization/head contract, `P`, `Q`, Fisher whitener `L`, global `lambda`, and owner-key bank. **Predeclare owner index 0**, not key 41 or whichever key performed best in E2. Use the exact formula `angles = lambda * (L @ key_bank[0])` **once**, no repeated whitening or model-specific strength retuning. Record the E1 receipt digest in all E3 outputs.

### E2 group0 (read-only)

Portable Llama E2 is **not** organized like Qwen E2. `klrd_rs/portable/e2.py` freezes a larger 5,000-prompt cohort, but the existing completed phase is `PILOT_ONLY`, i.e. **group_index 0, 1,000 prompts per condition**. This is sufficient for E3's fixed **1,000-prompt final evaluation population**. **Do not require full E2 5,000 generation.**

Read and verify the actual portable paths under `runs/llama32_3b/e2/<run_id>/pilot/`:

- `provenance/{identity,cohort_manifest,run_identity}.json` and `report/summary.json`.
- `private/prompts.jsonl` — 5,000 cohort metadata, from which select **only the predeclared group0 1,000 IDs in frozen order**.
- `private/generation/primary/clean/batch_*.json` and `private/generation/primary/0/batch_*.json`.
- `private/scores/primary/condition_clean.npz`, `condition_0.npz`, and their checksum/identity sidecars; score batch receipts as appropriate.

All source artifacts must match the same frozen E1 digest, E2 group0 IDs/order, model revision and sampling identity. These E2 512-token records may serve only as **read-only provenance/cohort authority**; **DO NOT use their texts/scores as 1024-token observations**. For final E3 evaluation, regenerate and score **fresh 1024** clean/teacher/merged-student responses on the same group0 prompts. Do not use any historical Qwen E2/E2B cache or prompt responses.

## 3. Training: reuse Qwen E3 loss and LoRA exactly

Keep the established E3 `TeacherStudent`, `forward_kl`, `distill_backward` and `train.run` logic. Change only architecture/profile bindings:

- Teacher: clean Llama pre-final-RMSNorm residual, PEFT adapter disabled, FP32 and no-grad; exact E1 `RotationReadout.log_probs(residual, angles)` with `tau=0.8` applied once.
- Student: clean Llama + **trainable backbone LoRA**; unrotated native final RMSNorm/lm_head frozen FP32. Loss per eligible response prediction position is **full-vocabulary forward KL** `sum(q * (log q - log p))`, including EOS in the vocabulary, with correct causal masking and normalization over the whole accumulation window. No CE/SFT, reverse KL, hidden-state MSE, verifier-score loss or additional objectives.
- Preserve LoRA `r=16`, `alpha=32`, `dropout=0`, 7 projections `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`; LR `1e-5`, max 2 epochs, batch1, gradient accumulation16, warmup0.03, weight_decay0, max_grad_norm1, existing gradient checkpointing, FP32 master, BF16 autocast student **backbone only**, FP32 final tails; use historical checkpoint resume/optimizer-state policy.
- Prepare and freeze **10k/1k disjoint train_gen prompts** independent of **Llama** E1 calibration/evaluation and E2 group0/test population. Generate clean Llama training/validation responses (fixed historical training length512, as clarified above). Never train on Qwen responses, UltraChat supplied assistant answers, exact teacher/E2 test outputs, or held-out final prompts. Reuse only valid Llama-specific clean generation caches if already present, with hash/identity checks.
- Choose **minimum validation teacher forward KL only**. From a **fresh clean Llama + fresh LoRA** (not a Qwen or pilot adapter), save `checkpoints/best_adapter` and merge into ordinary `LlamaForCausalLM`; save/reload smoke-check logits and native generation, **with no runtime fingerprint hook/key** on the deployed student. A successful training KL is **not** itself a claim of correct-key verification.
- Architecture-aware validation must support Llama model type, final norm/epsilon, original LM head, tokenizer chat template and EOS; do **not** naive string-replace `qwen2`. `e3/generation.py::_worker`, `e3/train.py::_model/merge`, `e3/teacher.py` currently have Qwen-specific checks. Preserve Qwen-only legacy checks when invoked from legacy Qwen runs.

## 4. FINAL output evaluation — 1024 only

Prepare **one fixed 1,000-prompt group0 cohort** and save exactly one final `eval1024/` output. Generate **all 3 conditions freshly** at max_new_tokens1024:

1. **clean:** ordinary pinned clean Llama (no fingerprint).
2. **teacher:** frozen exact rotation with `owner key 0` using **portable Llama** vLLM rotation class (`portable/vllm_llama.py`), *not* the Qwen-specific `e3full/teacher.py` unchanged.
3. **full_student:** ordinary merged full LoRA Llama, **no key, no rotation, no custom vLLM model**.

Preserve sampling `tau=.8`, unrestricted top-k/top_p1, native EOS, Llama chat template, fixed deterministic per-condition/per-prompt seeds and the prompt order; actual values must be pinned in this E3 run's protocol. **Do not claim token-for-token numerical equality to earlier 512-token samples**. Never silently truncate prompts or completions. Verify only **decoded visible returned text re-tokenized with the pinned clean HF Llama tokenizer**, using the frozen E1 geometry/whitener and `portable.e2.LlamaTextVerifier`. The same verifier must score clean/teacher/full student; do not re-use Qwen scoring backend or use sampled native token IDs as primary targets.

Report final correct-key TPR, clean FPR, 20 predeclared wrong-key controls, cosine and spherical p-values at `alpha = {0.01, 0.0001}` for `Q = {20,50,100,1000}`. Freeze Q20/Q50 subdivisions of the same 1,000 group0 IDs deterministically (1000 gives 50/20/10/1 groups respectively). State explicitly that groups are disjoint **within** Q, nested/across Q and only one group at Q1000; avoid false independent-sample or universal FPR claims. Include failure/zero-vector/EOS/truncation/length/quality diagnostics and uncertainty based on available independent groups. **Do not fit an empirical threshold on clean E3 responses**.

## 5. FINAL ARC-Challenge — only three models

Adapt the existing `e3full/arc.py` to compare **clean Llama / exact frozen teacher / merged full student**. Keep the existing `klrd_arc` + `lm_eval==0.4.13` zero-shot `ARC-Challenge` **native multiple-choice answer-choice loglikelihood**, `acc_norm,none`, full test set, same task configuration, identical prompt formatting and matched FP32 model precision. The Llama exact teacher hook is model-aware at pre-final-RMSNorm and applies the same E1 rotation exactly once; student and clean are standard HF Llama. Record original task/dataset/source hashes and `accuracy`, correct/total and delta vs clean. **No pilot model, no extra utility benchmarks, no checkpoint selection using ARC.** If harness compatibility genuinely blocks Llama, report it as `BLOCKED` and do not silently switch metrics or datasets.

## 6. FINAL high-fidelity paraphrase — 1024 only

Portable Llama E2 has **no corresponding frozen E2B run_002**. Before looking at any E3 student scores, deterministically select **400 IDs from the frozen 1,000 group0 IDs**, freeze the selection/seed/order/groups and keep the same fixed original 1024 outputs for **clean, teacher, full student**. The expected groups are Q20=20, Q50=8, Q100=4.

Reuse *unchanged* the existing Qwen E2B `high_fidelity_v1` paraphrase instruction, model identifier (`gpt-5-mini-2025-08-07`), transport, retries, response fidelity/quality diagnostics and accepted-result caching. Generate **400 paraphrases per condition, 1,200 total**; do not substitute old Qwen paraphrases, 512-text paraphrases or prompt IDs. API receives only required original text/instruction, **never secret keys, geometry or private verifier scores**. Verify original vs paraphrased returned text with the **same** frozen Llama text verifier, the two fixed α levels (1% and 0.01%), correct key/wrong keys/clean controls, and report TPR drop, cosine changes, length/numeric/semantic-quality warnings. Preserve all accepted responses; no score-based filtering or selective reruns.

**Paid API must be opt-in:** `bash run_llama_e3.sh` runs training → eval1024 → ARC-C → report without paid paraphrase by default. Provide a single explicitly named opt-in env flag/command for running paraphrase, then recompute the final report. If API is unavailable, label the stage `NOT_RUN` or `BLOCKED_API` without invalidating completed non-API stages.

## 7. Final reports only (no artificial Qwen table parity)

Provide *five* useful final sections/tables, not an imposed historical six-table shape:

1. **Full 10k/1k training:** actual eligible sequences/tokens, training/validation KL, clean baseline KL and selected epoch/checkpoint; LoRA/hardware/runtime metadata and merge receipt.
2. **1024 original fingerprint:** clean/teacher/full model TPR/FPR, Q20/50/100/1000, both α, wrong-key summaries, confidence intervals, cosine/p-value evidence and teacher–student gap.
3. **1024 paraphrase:** original/paraphrase TPR/FPR, cosine drop, wrong-key specificity, quality caveats, API usage; absent stage explicitly `NOT_RUN`.
4. **ARC-C:** accuracy, correct/total and delta versus clean for 3 models.
5. **Generation utility and reliability at1024:** length/eligible tokens, EOS, truncation, empty/repetition, timing if measured, fixed examples kept private, caveats.

Avoid creating `eval512/`, any 512-fingerprint reports, 512-vs-1024 tables, pilot-vs-full tables or speculative claims. State differences vs historical Qwen E3 honestly: Llama direct full (no pilot), final 1024 only, separate fixed Llama E2 group0 and new Llama-specific paraphrase selection. **Do not describe the study as distillation attribution.** Report mode is offline: no model loads, generation, ARC or API calls.

Keep public-safe CSV/Markdown + concise status/receipt summary, with keys/weights/optimizer/raw prompts/responses/API credentials private. A review ZIP is **optional**; Codex must neither generate nor deliver a ZIP/results, and no user-visible result may be claimed until the user runs the server commands.

## 8. Minimal code changes, resumability and commands

- Prefer `klrd_rs/portable/e3.py` plus small adapters/entrypoint rather than a fork of the E3 kernel. Preserve unchanged original Qwen CLI/defaults/profile semantics. Add Llama-only provenance and group0 loader using E1/E2 receipt checks; use a new run namespace `runs/llama32_3b/e3/full/run_001/`. E1/E2 artifacts remain **read-only**. Do not change previous E3/Qwen resume metadata or run folders.
- One entrypoint `main_portable_e3_full.py --profile llama32_3b` (or equivalently small wrapper), with explicit `--e1`, `--e2`, `--output` and modes `train`, `evaluate` (**1024 only**), `arc-c`, `paraphrase`, `report`.
- One standalone resumable `run_llama_e3.sh`. It must **never run E1, E2, E3 pilot, eval512, or hidden searches/sweeps**. Stable hashes/provenance for model/tokenizer/E1/E2 group0/data partitions/keys/config/phase outputs. Each phase uses robust atomic/resumable receipts; do not discard committed generations, optimizer/checkpoints, verifier batches or accepted paid API responses after interruption. For 24h server jobs provide independent phase commands; do not submit PBS jobs yourself.

Example server commands (Codex must make them exact for its implementation; use actual validated E2 run ID):

```bash
# Run/resume E3 Full without API charges (training -> FINAL 1024 evaluation -> ARC-C -> report)
bash run_llama_e3.sh

# Individual phases for separate server jobs:
python main_portable_e3_full.py --profile llama32_3b --mode train
python main_portable_e3_full.py --profile llama32_3b --mode evaluate
python main_portable_e3_full.py --profile llama32_3b --mode arc-c
python main_portable_e3_full.py --profile llama32_3b --mode report

# Paid API: explicit separate command/flag only (choose exact opt-in syntax):
KLRD_LLAMA_E3_ENABLE_PAID_PARAPHRASE=1 bash run_llama_e3.sh
```

The paid flag must not re-run completed stages; it performs pending paraphrases then refreshes report. On missing E1/E2 receipts, mismatched model/source IDs, malformed caches or a genuinely unsupported Llama native readout, **fail loudly** rather than falling back to Qwen or inventing successful outputs. Do not introduce an extra HF–vLLM parity campaign, multiple model/key sweeps, additional null calibration or another E3 training mode merely to make the code runnable. Record unverified numerical-parity evidence as a limitation; validate the exact required scientific contracts on the server when genuinely necessary.

## 9. What Codex should deliver (source only)

- Make the minimal source changes in repo and give **one concise summary** of modified files, exact training/eval/paraphrase/ARC contract, and working user-run commands; document any genuine implementation blocker rather than claiming PASS.
- Add `README_LLAMA_E3.md` explaining **direct full 10k/1k** and **final 1024-only evaluation**, stage outputs, resume, and paid API opt-in.
- No local model downloads, inference, GPU tests, benchmark runs, heavy dependency installs, paraphrase/API calls, PBS submission, result generation or ZIP packaging by Codex. User will run on GPU server and share results for analysis.
- **Do not request a large unit-test campaign**. Implementation and routine code hygiene are Codex's responsibility; do not turn this task into new research experiments or exhaustive testing.

**Acceptance condition:** On the GPU server, one `bash run_llama_e3.sh` starts/resumes **direct Llama E3 FULL**; it generates the five final result sections (paraphrase only after explicit opt-in), uses exactly Llama E1/E2/keys, produces an ordinary weight-resident fingerprinted Llama checkpoint, and never runs an E3 pilot or evaluates at 512 tokens. The historical Qwen E3 remains unaffected.
