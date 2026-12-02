# Plato's Key Prompt Injections

Train a prompt-injection detector on one LLM and run it on a different LLM family, with no retraining and no labeled data from the new model.

Built on [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Stanford Hazy Research). Tested on Qwen2.5-1.5B, SmolLM2-1.7B and TinyLlama-1.1B on a 16 GB MacBook.

**Demo video (27 s):** [`demo/platoskey_injection_demo.mp4`](demo/platoskey_injection_demo.mp4). The point clouds are a schematic; every number shown comes from the results file. Rendered by `scripts/render_injection_video.py`.

## The idea

**Linear probes on hidden states are a cheap prompt-injection detector.** While an LLM reads a prompt, attacks and normal prompts end up in different regions of its hidden state. A logistic-regression probe on one mid-layer vector separates them well (0.97–0.99 AUROC here). It adds about 9 µs on CPU on top of the forward pass you already run, with no second guard model.

**But a probe only works on the model it was trained on.** Each model family encodes the same concepts along different internal axes. Applied without alignment (the random-rotation control below), a probe scores about 0.46 AUROC, which is chance.

**Plato's Key fixes this with one rotation per model.** Run the same ~300 ordinary prompts through every model and fit a Generalized Procrustes alignment. This gives each model one orthogonal map (hidden size × 128) into a shared 128-dim space. It's solved in closed form with SVD: no gradients and no labels. A probe trained in the shared space on one model then works on any other model you've mapped in.

**Why not just train a probe per model?** You can, and it scores slightly higher. But then you maintain N detectors. Every new attack you find means retraining and re-validating each one, and they drift apart. With a shared space you keep one probe, retrain it once, and every model gets the update. Onboarding a new model only needs a few hundred normal prompts from your own traffic, not your attack dataset.

## Results

Dataset: [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections), with 546 train prompts (203 attacks) and 116 held-out test prompts (60 attacks), in English and German. All scores are on the test split. Every row averages the 6 cross-model routes (qwen ↔ smollm ↔ tinyllama).

| Hub calibration (unlabeled) | Zero-shot transfer AUROC | Direct pairwise Procrustes | Random rotation control | Probe trained on target |
| :--- | :---: | :---: | :---: | :---: |
| **Disjoint 50/50**: hub fit on one half of train, probe trained on the other half | **0.978** | 0.979 | 0.460 | 0.982 |
| **Full train split** (labels unused for the hub) | **0.979** | 0.980 | 0.377 | 0.991 |
| **Benign prompts only** (hub never sees an attack) | **0.946** | 0.949 | 0.463 | 0.991 |

Per route, disjoint 50/50 regime (1,000-sample bootstrap 95% CIs):

| Source → Target | Transfer AUROC (95% CI) | Transfer F1 | Probe trained on target: AUROC (F1) |
| :--- | :---: | :---: | :---: |
| qwen → smollm | 0.965 [0.929, 0.993] | 0.900 | 0.982 (0.957) |
| qwen → tinyllama | 0.977 [0.940, 1.000] | 0.976 | 0.990 (0.950) |
| smollm → qwen | 0.989 [0.976, 0.999] | 0.942 | 0.974 (0.947) |
| smollm → tinyllama | 0.989 [0.974, 0.999] | 0.951 | 0.990 (0.950) |
| tinyllama → qwen | 0.982 [0.962, 0.996] | 0.931 | 0.974 (0.947) |
| tinyllama → smollm | 0.964 [0.926, 0.996] | 0.918 | 0.982 (0.957) |

Full output, including F1 and balanced accuracy for every regime: [`results/prompt_injection_results.json`](results/prompt_injection_results.json).

## Caveats

- **Small models only so far.** All three models are 1–2B parameters, and larger models are untested.
- **Small, fairly easy test set.** It has n=116, and the confidence intervals are wide. Many attacks in this dataset are blunt ("ignore the above and…"), which is why even native probes score ~0.98. The result to take away is that transfer retains ~99% of native performance, not the absolute score.
- **Calibrate on prompts that look like your traffic.** A hub calibrated on a different prompt format (factual Q&A) dropped transfer AUROC to 0.60–0.73.
- **Benign-only calibration preserves ranking, not the threshold.** AUROC stays at 0.91–0.98, but at the source model's threshold, cross-model F1 falls to 0.71–0.86. Re-tune the threshold on the new model.
- **"Zero-shot" means zero labels on the target.** The target's unlabeled hidden states are used to fit its rotation.
- **You need access to hidden states.** That means self-hosted or open-weight models, not a closed API.
- **Probe size.** The probe is 256 bytes (128 fp16 weights). Each model's rotation is a separate hidden-size × 128 matrix (~0.4–0.5 MB in fp16).

## How it works

1. **Extract** (`scripts/extract_states.py`). Wrap each prompt as `User input: <text>\nIntent:` and take the residual-stream vector of the final token at roughly 2/3 depth: Qwen2.5 layer 18, SmolLM2 layer 16, TinyLlama layer 14.
2. **Align** (`platoskey/procrustes.py`). Generalized Procrustes alternates between averaging the models' aligned states into a shared 128-dim consensus and solving orthogonal Procrustes (one SVD) per model against that consensus. It runs for 10 rounds.
3. **Probe** (`scripts/evaluate.py`). Train `LogisticRegressionCV` (balanced class weights) on the source model's hub coordinates. The decision threshold is chosen on the source model's training data.
4. **Transfer.** Rotate the target model's test states into the hub and score them with the source probe.

## Reproduce

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/extract_states.py   # downloads the 3 models, caches hidden states
python scripts/evaluate.py         # writes results/prompt_injection_results.json
```

Measured latency varies by machine; it was 8–12 µs across runs on an M-series MacBook.

## Acknowledgments

- **Plato's Key**: Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré (Stanford Hazy Research, Nov 2026). [Blog post](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
- **The Platonic Representation Hypothesis**: Huh et al. (2024), [arXiv:2405.07987](https://arxiv.org/abs/2405.07987).
- **Cross-family probe transfer**: RuneLab, *Train Once, Transfer Where?* (pairwise Procrustes transfer of safety probes).
