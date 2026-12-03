# Diffusion Steering — DSC 180A Quarter 1 Project

Checkpoint report: https://drive.google.com/file/d/1g770Y5qUykiv7fV8qXJDeAzsil7pHX60/view?usp=sharing

Quarter 1 report: https://drive.google.com/file/d/11aLEcrjLj_4_UBijEI7rnTQJxcdCx2kC/view?usp=sharing

## Project question

> **Can we steer a diffusion model to make a specific visual edit, such as adding a requested amount of background
> blur, while preserving everything else in the scene?**

Blur and scene preservation pull against each other. An edit strong enough to blur the background tends to also
change the subject, the layout or the content. A blurrier-looking image is therefore not success. Success means the
requested blur is reached **and** the subject and background are preserved. Every method is compared with simply
blurring the background of the finished image ("post-processing").

**What this project is.** We study how to *steer* a diffusion model, that is, push its samples toward a desired
property without retraining it. The work has three parts, each reproducible from this repository:

1. **Checkpoint: diffusion models and classifier-free guidance (CFG).**
   - Sampling, class conditioning and CFG sweeps with NVIDIA's pretrained EDM models on CIFAR-10 (course lab
     parts 1–6).
   - Full-data EDM training: FID 412 → 50.2 in about 14 GPU hours.
   - A CFG network trained from scratch on MNIST.
2. **Replication of the NA-RFM paper** (Wang, Belkin and Wang, ICML 2026), Table 2 on CIFAR-10: noise alignment plus
   RFM activation steering. We reproduce its accuracies to within about 1–2 points.
3. **After the checkpoint: steering a real edit and diagnosing it.** We used the same steering tools to add
   background blur (depth of field) in Stable Diffusion 1.5 while keeping the scene. When that failed, we ran 47
   small pre-planned experiments to find out why, including a study of a trained blur editor (BokehDiff).
   - Main finding: steering moves classes well, but changes the scene before it changes the blur.
   - A trained editor plus a calibrated request reaches the requested blur in 73% of fresh scenes.

Work after round 47 continues in a second repository,
[DSC180-Capstone](https://github.com/evelynzhang5/DSC180-Capstone) (see [Continuation](#continuation-rounds-48-onward-separate-repository)).

### Replication: what to run, in order

| Step | Where | Time (GTX 1080 Ti) | Reproduces |
|---|---|---|---|
| 0. Set up a pod and clone | [Setup](#setup) | 5 min | — |
| 1. `cifar10_parts1_3.ipynb` | [Part 1](#1-lab-parts-13-sampling-and-cfg-about-1-minute-on-a-gpu) | 1 min | lab figures 1–6 |
| 2. `scripts/dsmlp_run_all.sh` | [Part 1](#2-lab-parts-46-and-full-data-edm-training-one-6-hour-dsmlp-job) | about 6 h | lab parts 4–6, EDM training |
| 3. `train_mnist.py train` / `eval` | [Part 1](#3-mnist-cfg-network-runs-on-a-laptop-cuda-apple-mps-or-cpu) | 22 min (laptop) | MNIST CFG figures |
| 4. `bash cifar10_replication/dsmlp_replicate.sh` | [Part 2](#part-2-replicating-the-na-rfm-paper-cifar-10-table-2) | about 6.5 h (smoke test: minutes) | NA-RFM Table 2, sweep, 2,048-image runs |
| 5. Any round: `git switch <branch>` then its launcher | [Part 3](#how-to-rerun-a-round) | varies by round | that round's results |

You can view every saved result without a GPU: the notebooks are stored with their outputs,
`cifar10_replication/results_notebook.ipynb` shows the replication, and each round branch has its results in
`quarter2/<folder>/results/`.

## Repository layout

| Path | Contents |
| --- | --- |
| `cifar10_parts1_3.ipynb`, `cifar10_edm_lab.ipynb` | Part 1: course lab notebooks (saved with outputs) |
| `train_mnist.py`, `mnist_guidance_lab.py` | Part 1: MNIST CFG network (training, evaluation, U-Net, sampler, classifier) |
| `scripts/` | Part 1: DSMLP batch jobs, snapshot FID, training-curve plot |
| `cifar10_replication/` | Part 2: NA-RFM replication (`replicate.py`, pod script, README, all results) |
| `quarter2/README.md` | Part 3: index of rounds 1–47 with one-line results; each round's code is on its own `q2-*` branch |
| `figures/`, `results/` | Part 1 figures and small result files |
| `notes.md` | Checkpoint findings, part by part, and run log |
| `requirements.txt` | Packages added on top of the DSMLP `scipy-ml` image |

Downloaded data, model weights and run outputs (`downloads/`, `outputs/`, `*.pt`, `*.pkl`) are not in git. The
scripts fetch them, at pinned versions with checksums, or regenerate them.

## Setup

CIFAR-10 work runs on a DSMLP GPU. From your laptop:

```bash
ssh UCSD_USERNAME@dsmlp-login.ucsd.edu
launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -c 4 -m 16    # 1 GPU, 4 CPUs, 16 GB RAM
```

Open the printed Jupyter URL (campus network or VPN), open a terminal, and run:

```bash
git clone https://github.com/evelynzhang5/dsc180-diffusion-steering.git
cd dsc180-diffusion-steering
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Keep the image's CUDA-enabled PyTorch (requirements.txt does not replace it).
The first notebook run downloads about 720 MB of data and checkpoints and checks
their SHA-256 hashes.

<details>
<summary>Off-campus access and the downloaded files</summary>

To reach Jupyter without the VPN, open a tunnel in a second laptop terminal
(PORT is the port in the printed URL), then replace
`http://dsmlp-login.ucsd.edu:PORT` with `http://localhost:8889` in that URL:

```bash
ssh -N -L 8889:dsmlp-login.ucsd.edu:PORT UCSD_USERNAME@dsmlp-login.ucsd.edu
```

Never commit the Jupyter token.

| Asset | Source |
| --- | --- |
| CIFAR-10 train/test | Hugging Face uoft-cs/cifar10, revision 0b2714987fa478483af9968de7c934580d0bb9a2 |
| EDM unconditional and conditional checkpoints, FID reference statistics | NVIDIA EDM pretrained CIFAR-10 models |
| Inception feature network (FID) | NVIDIA StyleGAN3 release |
| ResNet-56 classifier (label accuracy) | chenyaofo/pytorch-cifar-models |
| EDM source | NVlabs/edm commit 008a4e5316c8e3bfe61a62f874bddba254295afb |

Exact URLs and checksums are in the notebooks' download cell.
</details>

## Part 1: checkpoint work — diffusion and classifier-free guidance on CIFAR-10 and MNIST

### 1. Lab parts 1–3: sampling and CFG (about 1 minute on a GPU)

Run all cells of `cifar10_parts1_3.ipynb`, or from the terminal:

```bash
python -m jupyter nbconvert --to notebook --execute cifar10_parts1_3.ipynb --output cifar10_parts1_3.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
```

| Figure (`figures/parts1_3/`) | What it shows |
| --- | --- |
| `01_unconditional_samples.png` | 30 unconditional samples (seed 0) |
| `02_unconditional_trajectory.png` | how 3 images form as noise is removed |
| `03_conditional_samples.png` | 8 samples per class (seed 1) |
| `04_cfg_cat_grid.png` | "cat" at w = 0, 1, 1.5, 2, 3, 4 (seed 2) |
| `05_cat_trajectory_w1.png`, `06_cat_trajectory_w4.png` | how a cat forms at w = 1 vs. w = 4 |

All use EDM's 18-step sampler (σ from 80 to 0.002, ρ = 7).

### 2. Lab parts 4–6 and full-data EDM training (one 6-hour DSMLP job)

`scripts/dsmlp_run_all.sh` runs both notebooks and then trains EDM on all of
CIFAR-10 for the rest of the pod's time. Submit it from dsmlp-login:

```bash
launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -c 8 -m 64 -B -N steer-run -- \
    bash -c "$(cat scripts/dsmlp_run_all.sh)"
```

On a GTX 1080 Ti, parts 4–6 took 135 minutes and training used the remaining
197. To continue training in a 12-hour pod and then measure FID per snapshot:

```bash
bash scripts/dsmlp_train_edm.sh 12 run2          # trains, then runs scripts/edm_snapshot_fid.py
python scripts/edm_combine_runs.py               # joins both runs into one plot
```

| Figure | What it shows |
| --- | --- |
| `figures/lab/07_fid_2d.png` | FID in two dimensions (part 4) |
| `figures/lab/08_cfg_sweep_acc_fid.png` | accuracy, FID and FID_class against w (part 5) |
| `figures/lab/09_part6_loss_fid_snapshots.png` | small-data training: loss and FID (part 6) |
| `figures/lab/10_part6_samples_n100.png`, `11_part6_samples_n1000.png` | samples across training, 100 and 1,000 images |
| `figures/lab/12_part6_nearest_n100.png`, `13_part6_nearest_n1000.png` | samples beside their nearest training images |
| `figures/lab/14_part6_cfg_grid_n100.png`, `15_part6_cfg_grid_n1000.png` | one-network CFG grids, w = 0, 1, 2, 4 |
| `figures/edm_train/loss_fid_combined.png` | full-data training: loss and FID over both runs |

The `figures/lab/` images are the saved outputs of `cifar10_edm_lab.ipynb`,
extracted in cell order.

<details>
<summary>Results tables (parts 5 and 6, full-data training)</summary>

**Part 5, CFG sweep** (two-network CFG, 1,000 images per w, balanced classes;
`results/cfg_sweep_n1000.json`). The classifier scores 94.4% on real test images.
These 1,000-image FIDs can only be compared with each other.

| w | 0 | 1 | 1.5 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- | --- |
| label accuracy | 11.5% | 95.5% | 98.7% | 98.8% | 99.5% | 98.9% |
| FID | 31.19 | 31.33 | 31.44 | 33.05 | 36.03 | 39.03 |
| FID_class (100 per class) | – | 112.1 | 107.6 | 108.9 | 112.4 | 117.5 |

**Part 6, training on 100 and 1,000 images** (7.0M-parameter U-Net, label
dropout 0.1, batch 64, FID on 1,000 samples per snapshot):

| update | 4,000 | 8,000 | 12,000 | 16,000 | 20,000 |
| --- | --- | --- | --- | --- | --- |
| FID, 100 images | 75.8 | 92.2 | 104.8 | 106.6 | 108.6 |
| FID, 1,000 images | 93.9 | 111.3 | 124.9 | 124.9 | 130.7 |

Median pixel distance to the nearest training image: 100-image model 1.3
(real test images 23.7); 1,000-image model 14.0 (real 21.3). One-network CFG
label accuracy at w = 0, 1, 2, 4 (100 samples each): 8%, 93%, 100%, 100%
(100 images); 6%, 49%, 76%, 89% (1,000 images).

**Full-data EDM training** (`--cond=0 --arch=ddpmpp --batch=512`, all 50,000
images; FID on 1,000 samples per snapshot; `results/edm_train/`,
`results/edm_train_run2/`):

| million images seen | 0 | 0.50 | 1.00 | 2.01 | 3.01 | 4.02 | 4.52 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FID | 412.4 | 105.5 | 76.5 | 67.7 | 56.2 | 52.2 | 50.2 |

Run 1 stopped at 1.20 million images (3.3 hours). Run 2 started from its
1.00-million snapshot with `--transfer` (new optimizer) and trained 3.76 million
more (10.6 hours). It saves its optimizer state every 10 ticks (`--dump=10`), so
it can be continued exactly with `--resume`. Snapshots stay on DSMLP.
</details>

### 3. MNIST CFG network (runs on a laptop: CUDA, Apple MPS or CPU)

The lab's U-Net trained from scratch on the 60,000 MNIST training digits, with
the label dropped (set to "no label") for 10% of examples, then sampled at
w = 0, 1, 2, 4:

```bash
python train_mnist.py train                      # about 22 min on an Apple M-series GPU
python train_mnist.py eval --out figures/mnist   # 5,000 samples per w
cp outputs/mnist_cfg/loss.png figures/mnist/
```

| Figure (`figures/mnist/`) | What it shows |
| --- | --- |
| `loss.png` | training loss per step |
| `cfg_grid.png` | one row per w, digits 0–9, same noise in every row |
| `cfg_metrics.png` (and `.csv`, `.json`) | label accuracy, FID, FID_class and pixel spread per w |

<details>
<summary>Training and evaluation settings</summary>

30 epochs, batch 256, AdamW at 2e-4 with warmup and cosine decay, EMA 0.999,
clean-image MSE on the lab's cosine path, seed 0. Sampling uses the lab's
16-step DDIM sampler; image i asks for digit i mod 10, with the same starting
noise for every w. FID uses the course's frozen digit classifier (128 features)
against the 10,000 test digits, so it is not comparable with Inception FIDs;
the JSON also records real digits' FID as a reference value. FID_class at w = 0 is not
meaningful, since w = 0 ignores the label. To score the course's pretrained
generator instead, add `--checkpoint generator.pt --out outputs/mnist_course`.
</details>

## Part 2: replicating the NA-RFM paper (CIFAR-10, Table 2)

Wang, Belkin and Wang, "General and Efficient Steering of Diffusion Models", ICML 2026
([arXiv 2602.11395](https://arxiv.org/abs/2602.11395); code
[isotrivial/na-rfm](https://github.com/isotrivial/na-rfm)). All code, results and
logs are in [`cifar10_replication/`](cifar10_replication/); its
[README](cifar10_replication/README.md) has the full details. Someone with this
repository and a GPU can rerun every step with the commands below.

### Data, model checkpoint and software

Install the packages, then let `setup` fetch the code, checkpoint and data (about 700 MB)
at fixed versions and apply the two code fixes:

```bash
python -m pip install --user datasets scikit-learn scipy transformers gdown
python cifar10_replication/replicate.py setup
```

| Item | Version / source |
| --- | --- |
| Paper code, [na-rfm](https://github.com/isotrivial/na-rfm) | commit `8e9619bc6735b03d73056bfdc13dd3659b96e127` |
| [Training-Free-Guidance](https://github.com/YWolfeee/Training-Free-Guidance) (TFG: U-Net and FID code) | commit `f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77`, cloned into `na-rfm/baselines/tfg` |
| Diffusion model checkpoint `openai_cifar10.pt` (improved-DDPM U-Net, 210 MB) | TFG's Google Drive, file id `1eInndCjx389Tl45kfmntVo23f_-82bHl`, md5 `2754c3e3c778ef6e0ab98e8aacaefaf9` (checked) |
| CIFAR-10 | Hugging Face `uoft-cs/cifar10` (downloaded automatically) |
| Accuracy evaluator (the paper's) | Hugging Face `ahsanjavid/convnext-tiny-finetuned-cifar10` |
| Python packages | DSMLP `scipy-ml` image (PyTorch, torchvision, matplotlib) plus `pip install datasets scikit-learn scipy transformers gdown` |

If `gdown` fails, download `openai_cifar10.pt` by hand from
[TFG's folder](https://drive.google.com/drive/folders/1fS7dKpO4O-FjaLwuRXuHBxEOlkqMMTGh)
into `downloads/narfm/na-rfm/data/checkpoints/`. Everything downloaded or generated goes
to `downloads/narfm/` (about 2 GB with the 2,048-image runs) and is not in Git.

**The two code fixes** (`setup` applies both):

1. na-rfm's `repro/evaluate_saved_samples.py` calls `load_dataset("cifar10")`, a name current
   `datasets` rejects; it becomes `load_dataset("uoft-cs/cifar10")`.
2. TFG's `evaluations/utils/torch_sqrtm.py` imports `scipy.linalg._matfuncs_sqrtm_triu`,
   which fails in SciPy 1.16 unless `scipy.linalg._matfuncs_sqrtm` is imported first; the
   fix adds that import.

### Run it

On DSMLP, start a pod with 1 GPU, 8 CPUs and 32 GB
(`launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -c 8 -m 32`), clone the repository, and
from its root run:

```bash
bash cifar10_replication/dsmlp_replicate.sh    # smoke test, then every stage below
```

It sets `OMP_NUM_THREADS=8`; without it a pod sees all of the node's cores and the PCA step
takes hours instead of minutes. Every stage skips work already on disk, so an interrupted
run resumes. On a GTX 1080 Ti: offline parts about 10 minutes, the five settings with FID
about 1.5 hours, the λ sweep about 1 hour, the 2,048-image runs about 3.5 hours.

### Command for each table and figure in the report

All outputs are in `cifar10_replication/results/`.

| Table or figure | Command | Output |
| --- | --- | --- |
| Everything below | `python cifar10_replication/replicate.py all sweep big` | all of `results/` |
| Gaussian denoisers (PCA, 1,000 directions per class) and RFM directions (block 9, σ = 0.21) for all ten classes; RFM AUC per class | `python cifar10_replication/replicate.py setup offline` | `rfm_auc.json` |
| Mean image and first PCA directions of two classes | `python cifar10_replication/replicate.py report` | `figures/pca_mean_directions.png` |
| Samples, five settings, 256 per class (seeds 0–255, 100 DDIM steps) | `python cifar10_replication/replicate.py generate` | `downloads/narfm/samples/` |
| Accuracy (ConvNeXt-Tiny) and per-class FID | `python cifar10_replication/replicate.py measure` | `quality_<setting>.json` |
| Sampling time at batch 64 (and 16) | `python cifar10_replication/replicate.py time` | `timing.json` |
| Table 2 comparison, per-class table, first 16 images of every class per setting | `python cifar10_replication/replicate.py report` | `report.md`, `figures/grid_<setting>.png` |
| Noise alignment only over λ = 1–12: accuracy against FID (paper's Figure 4) | `python cifar10_replication/replicate.py sweep` | `sweep.json`, `figures/sweep_acc_fid.png` |
| NA-RFM and noise alignment (λ = 3) at 2,048 per class; FID at 256 to 2,048 | `python cifar10_replication/replicate.py big` | `big.json`, `figures/fid_vs_images.png` |
| Quick end-to-end check (2 classes, 8 images) | `python cifar10_replication/replicate.py all --smoke` | `outputs/cifar10_replication_smoke/` |

To view the saved tables and figures without a GPU, open
[`cifar10_replication/results_notebook.ipynb`](cifar10_replication/results_notebook.ipynb).

### Results

256 images per class, GTX 1080 Ti. FID is per class against that class's 6,000 CIFAR-10
images, averaged over the ten classes. The paper's FIDs use 2,048 images per class, so they
are lower than ours for that reason alone; compare our rows with each other.

| Setting | Accuracy, ours | Accuracy, paper | FID, ours (256) | FID, paper (2,048) | s per image, batch 64 |
| --- | --- | --- | --- | --- | --- |
| Unguided (not in Table 2) | 10.0% | – | 157.8 | – | 0.199 |
| Noise alignment only, λ = 3 | 62.0% | 62.0% | 91.0 | 99.0 | 0.200 |
| Noise alignment only, λ = 8 | 79.8% | 80.0% | 111.0 | 120.0 | 0.200 |
| RFM only | 96.3% | 94.8% (94.3% at 256) | 94.9 | 40.3 | 0.398 |
| NA-RFM | 95.7% | 96.6% (97.9% at 256) | 94.1 | 41.4 | 0.340 |

At the paper's 2,048 images per class, our NA-RFM has accuracy 95.8% and FID 45.6 (paper
41.4). Noise alignment (λ = 3) has accuracy 62.4% and FID 37.1, against the paper's 99.0.
`results/report.md` has the per-class numbers, all figures and the comparison.

## Part 3: after the checkpoint — steering a real edit, and diagnosing why it fails (rounds 1–47)

After replicating NA-RFM on CIFAR-10, we applied the same steering tools to a harder, practical edit. The task: in
Stable Diffusion 1.5, add **background blur** (shallow depth of field) **while keeping the subject and scene
unchanged**. Simply blurring the background of the finished image ("post-processing") was the baseline every method
had to beat. When steering failed, we diagnosed why, then studied a dedicated blur editor (BokehDiff) to see what
a trained model does differently.

Each round is a small, pre-planned experiment on its own branch. Before running, its question, data, metric and
decision rule were written down in that round's README and committed. The full round-by-round index, with one-line
results, is [quarter2/README.md](quarter2/README.md).

### What we found

**A. Steering in controlled settings (MNIST, CIFAR-10; rounds 2, 5, 7, 8)**
- Readable is not the same as steerable. A direction that a probe reads well can still be a weak edit, and late
  edits are weaker than early ones.
- A confounded reference set produces a confounded edit. About 100 labels fix moderate bias.
- NA-RFM's accuracy losses on ship and truck come from noise alignment, not from RFM. Tuning the two strengths
  jointly removes them, and on those classes NA-RFM then beats RFM alone.
- With strength tuned, no alternative direction beat the paper's RFM direction.
- A small output audit predicts which side effects recur on new seeds. On the same seed, most of them are what the
  seed would have produced anyway.

**B. Steering depth of field in SD 1.5 (rounds 1, 3, 4, 6, 9–13, 16)**
- We reproduced the paper's depth-of-field steering: background sharpness falls 35.6%, against the paper's 27.6%.
  But the foreground falls just as much, and the scene content changes.
- No other direction (rounds 9 and 11) did better. Restricting the edit to the background (masking, round 10) did
  not keep the subject.
- Corrections based on the measured response (round 12) did no better than a random control. A 10% edit already
  moves the subject 38% as much as the full edit, because the damage is a change of layout.
- Timing (round 13): early steps cause the layout damage. Editing only late keeps the layout (IoU 0.81 vs 0.48) but
  reaches the blur target in 1 of 7 scenes.
- Post-hoc blur beat every steering variant.

**C. A trained blur editor, BokehDiff: control, precision, and activation edits inside it (rounds 14, 15, 17–42, 44, 45)**
- BokehDiff runs on our GPU (round 17), but its blur is not proportional to the request (round 18).
- Half precision in its blur attention turns mild blur into a staircase that skips about 3 px (rounds 20 and 21).
- Calibrating the request fixes most of the error: 70% of held-out cells in fp16 and 75% in fp32, rising to 88% on
  held-out content (rounds 19, 22 and 24).
- Under the tested designs, editing activations *inside* BokehDiff never beat simply adjusting the blur request. We
  tested spread steering, LoRA scaling, probes, measured-error steering, teacher activations and optimised edits
  (rounds 26 and 29–37). Round 38 later found that the error scores of rounds 29–37 used an sRGB reference; a
  linear-light reference fits much better.
- A depth-aware request rule raised target attainment from 0.24 to 0.51 (round 42). Precision alone did not explain
  the remaining misses (round 44).
- A monotone controller, confirmed on fresh scenes, raised attainment from 33% to **73%** on 21 scenes (round 45).
- Side studies:
  - Bokehlicious comparison (round 40): BokehDiff keeps focus better; Bokehlicious is closer to real RealBokeh
    captures.
  - Halo (round 41): the sharp band around the subject is not a model failure.
  - Boundary error (round 39): inconclusive.

**D. Transparent objects (rounds 43, 46, 47)**
- No single depth map both blurs what is seen through glass and keeps the glass sharp (round 43).
- Mixing BokehDiff's internal features does worse than blending its outputs (round 46).
- Separating the image into layers with a small U-Net, rendering, and compositing again cuts error by 36% on familiar
  synthetic glass (round 47). It does not generalise to new glass patterns or real glass.

**Overall.** In these settings, steering separates classes well, but it is a poor control knob for a spatial,
appearance-only edit: it changes the scene before it changes the blur. A trained editor plus calibration works far
better. That led to the continuation below.

### How to rerun a round

Every round runs on a DSMLP GPU pod, from the repository root of that round's branch:

```bash
git switch <branch>                      # from the table below
bash quarter2/<folder>/<launcher>.sh     # most launchers accept SMOKE=1 for a quick check first
```

- **Each launcher installs its own pinned packages** on top of the `scipy-ml` image. Its header comment says what it
  does and what it needs.
- **Small results** (JSON, figures) are committed in `quarter2/<folder>/results/`. Large outputs go to `outputs/`,
  which is not in git.
- **Prerequisites:**
  - *NA-RFM / SD rounds (1–16):* run `python cifar10_replication/replicate.py setup` once. It fetches na-rfm and TFG
    at their pinned commits. SD 1.5 downloads from Hugging Face on first use.
  - *BokehDiff rounds (17–47):* run round 17's launcher once (`git switch q2-bokehdiff-smoke && bash
    quarter2/bokehdiff_smoke/dsmlp_bokehdiff.sh`). It builds the BokehDiff virtual environment in
    `~/bokehdiff-smoke` at upstream commit `38ff937`, which later launchers reuse.
  - Rounds that read an earlier round's outputs say so in their README.
- **Rounds without a launcher:** round 6 was a human-labeling study (`pair_sheets.py` plus the labeling sheets). Round
  38 is CPU analysis of round 36's outputs.

| Round | Topic | Branch | Folder · launcher |
|---|---|---|---|
| 1 | SD text-to-image repair pilots | `q2-sd-pilots` | `sd_pilots/` · `dsmlp_smoke.sh`, `dsmlp_pilot2-4.sh` |
| 2 | MNIST steering diagnostics | `q2-mnist-steering` | `mnist/` · `dsmlp_audit.sh`, `dsmlp_bias_budget.sh` |
| 3 | SD reference-set bias | `q2-sd-bias` | `sd_bias/` · `dsmlp_sd_bias.sh`, `dsmlp_sd_audit.sh` |
| 4 | SD depth-of-field steering (paper setup) | `q2-sd-dof` | `sd_dof/` · `dsmlp_sd_dof.sh`, `dsmlp_zoom_control.sh`, `dsmlp_ref_bias.sh` |
| 5 | CIFAR-10 side-effect audit | `q2-cifar-audit` | `cifar_audit/` · `dsmlp_cifar_audit.sh` |
| 6 | Human labeling of steering changes | `q2-sd-labeling` | `sd_labeling/` · (no GPU) |
| 7 | NA vs RFM interplay | `q2-na-rfm-interplay` | `na_rfm_interplay/` · `dsmlp_interplay.sh` |
| 8 | Direction choice at tuned strength | `q2-direction-choice` | `direction_choice/` · `dsmlp_directions.sh` |
| 9 | Other directions at matched blur | `q2-sd-dof-direction` | `sd_dof_direction/` · `dsmlp_sd_dof_direction.sh` |
| 10 | Background-masked edit | `q2-sd-dof-masked` | `sd_dof_masked/` · `dsmlp_sd_dof_masked.sh` |
| 11 | Direction pilots | `q2-direction-pilots` | `direction_pilots/` · `dsmlp_pilots.sh` |
| 12 | Measured-response corrections | `q2-diagnostics` | `diagnostics/` · `dsmlp_diag.sh` |
| 13 | Edit timing | `q2-sd-dof-timing` | `sd_dof_timing/` · `dsmlp_timing.sh` |
| 14 | Learned blur operator | `q2-optical-operator` | `optical_operator/` · `dsmlp_optical.sh` |
| 15 | Bokeh renderers on real photos | `q2-real-bokeh` | `real_bokeh/` · `dsmlp_real_bokeh.sh` |
| 16 | Per-image fitted activation edit | `q2-fitted-edit` | `fitted_edit/` · `dsmlp_fitted.sh` |
| 17 | BokehDiff smoke test (builds its environment) | `q2-bokehdiff-smoke` | `bokehdiff_smoke/` · `dsmlp_bokehdiff.sh` |
| 18 | BokehDiff blur vs depth | `q2-bokehdiff-depth` | `bokehdiff_depth/` · `dsmlp_depth.sh` |
| 19 | Calibration confirmation | `q2-bokehdiff-confirm` | `bokehdiff_confirm/` · `dsmlp_confirm.sh` |
| 20 | fp16 vs fp32 attention | `q2-pisa-precision` | `pisa_precision/` · `dsmlp_precision.sh` |
| 21 | Fine request sweep | `q2-pisa-finesweep` | `pisa_finesweep/` · `dsmlp_finesweep.sh` |
| 22 | Calibration in fp32 | `q2-confirm-fp32` | `confirm_fp32/` · `dsmlp_confirm_fp32.sh` |
| 23 | Depth-map isolation | `q2-depth-isolation` | `depth_isolation/` · `dsmlp_isolation.sh` |
| 24 | Content dependence | `q2-attn-content` | `attn_content/` · `dsmlp_attn.sh` |
| 25 | Redesigned attention gate | `q2-pisa-gate` | `pisa_gate/` · `dsmlp_gate.sh` |
| 26 | Attention-spread steering | `q2-spread-steer` | `spread_steer/` · `dsmlp_steer.sh` |
| 27 | Kernel-shape check | `q2-kernel-check` | `kernel_check/` · `dsmlp_kernel.sh` |
| 28 | Locating the kernel shape | `q2-kernel-locate` | `kernel_locate/` · `dsmlp_locate.sh`, `dsmlp_scene8.sh` |
| 29 | Where can a feature edit correct the output? | `q2-steer-locate` | `steer_locate/` · `dsmlp_steer.sh` |
| 30 | Linear blur-error probe | `q2-blur-probe` | `blur_probe/` · `dsmlp_probe.sh` |
| 31 | Per-block LoRA scaling | `q2-lora-scale` | `lora_scale/` · `dsmlp_lora.sh` |
| 32 | Measured-error adaptive steering | `q2-measured-steer` | `measured_steer/` · `dsmlp_measured.sh` |
| 33 | Teacher-activation injection | `q2-teacher-steer` | `teacher_steer/` · `dsmlp_teacher.sh` |
| 34 | Optimised activation edit | `q2-teacher-opt` | `teacher_opt/` · `dsmlp_topt.sh` |
| 35 | Optimised edit with preservation | `q2-preserve-opt` | `preserve_opt/` · `dsmlp_pres.sh` |
| 36 | Depth probe and edits | `q2-depth-probe` | `depth_probe/` · `dsmlp_depth.sh` |
| 37 | Frozen normalisation | `q2-norm-freeze` | `norm_freeze/` · `dsmlp_freeze.sh` |
| 38 | Edge diagnostics (CPU) | `q2-edge-diag` | `edge_diag/` · (CPU scripts) |
| 39 | Boundary reference and error | `q2-boundary` | `boundary/` · `dsmlp_bound.sh` |
| 40 | BokehDiff vs Bokehlicious | `q2-compare40` | `compare40/` · `dsmlp_stage1.sh`, `dsmlp_stage3.sh` |
| 41 | Halo check | `q2-halo41` | `halo41/` · `dsmlp41.sh` |
| 42 | Depth-aware control rule | `q2-control42` | `control42/` · `dsmlp42.sh` |
| 43 | Transparent subjects | `q2-transparent43` | `transparent43/` · `dsmlp43.sh` |
| 44 | Precision diagnostic | `q2-precision44` | `precision44/` · `dsmlp44.sh` |
| 45 | Fresh-scene controller confirmation | `q2-confirm45` | `confirm45/` · `dsmlp45.sh` |
| 46 | Feature mixing vs output blending (glass) | `q2-feature46` | `feature46/` · `dsmlp46.sh` |
| 47 | Layer separation for glass | `q2-separate47` | `separate47/` · `dsmlp47.sh` |

## Continuation: rounds 48 onward (separate repository)

From round 48, the work moved to **[evelynzhang5/DSC180-Capstone](https://github.com/evelynzhang5/DSC180-Capstone)**.
That repository was reorganised around one question: can generation-time control produce a requested background blur
while preserving the scene? Its README has the current status, and each study has its own branch.
- **NA-RFM and TFG trained on same-scene CamEdit pairs** (round 48): no steering advantage.
- **Learned vs random directions** (rounds 49–50): no learned blur response beyond random.
- **Explicit-target guidance** (round 51): feasible on 15/32 fresh scenes, against 32/32 for post-processing.
- **Learned blur sliders** (study 4): fail.
- **Grounded attention plus NA-RFM** (study 5): planned.

The BokehDiff calibration and transparency code from rounds 40–47 was copied there as `bokeh/`.

## Plan for Quarter 2

**Question.** Can reference-based attention preserve scene structure while activation steering controls background
blur? And how much does that capability depend on fine-tuning?

**Why.**
- Our results so far show that blur control and scene preservation are hard to get together.
- Learned directions and sliders change texture or content before they produce enough defocus.
- Guiding toward an explicit blurred target can add blur during sampling, but the subject still changes.
- Bokeh Diffusion (Fortes et al., 2025) keeps the scene with *grounded self-attention*: queries come from the
  unedited reference run, and keys are drawn from both runs. But it trains its model with that mechanism. It is open
  whether the mechanism works on a frozen model, and whether steering can replace its learned blur conditioning.

**Next experiment** (study 5, frozen plan in DSC180-Capstone, branch `q2-ground55`). This is an untrained adaptation
of Bokeh Diffusion's attention rule on frozen SD 1.5:

| Arm | Purpose |
|---|---|
| Unsteered reference | Baseline |
| Grounded attention only | Does grounding itself change the image? |
| NA-RFM only | Existing steering baseline |
| **NA-RFM + grounded attention** | Is the scene preserved while blur remains? |
| Random direction + grounding | Is any benefit specific to the learned direction? |

Each arm is judged by target blur reached **and** subject and background preserved, over all 21 development scenes.
- **Preservation improves and useful blur remains:** confirm on fresh scenes.
- **Both scene change and blur shrink:** grounding just suppresses the edit.
- **Learned and random directions perform alike:** no blur-specific benefit is shown.

**After that.**
- Study what Bokeh Diffusion's fine-tuning contributes, and whether a simpler method could replace it, using matched
  ablations where compatible weights exist.
- Possibly compare an unconditioned adapter with a mask-conditioned one, to test whether spatial information is what
  learned blur control is missing.
- Any chosen configuration is confirmed once on fresh scenes. We make no claim of an advantage over post-processing
  until something beats it.

The full proposal is
[proposal.md in DSC180-Capstone](https://github.com/evelynzhang5/DSC180-Capstone/blob/main/proposal.md).

## Contribution statement (human and AI)

**Evelyn Zhang** chose the project and its research question within the course's
diffusion-steering topic; set up the GitHub repository and DSMLP access; supplied
the course materials (assignment, lab notebooks, LaTeX template); brainstormed
directions for online research; set the timeline and to-do list; decided which GPU
to use and when to stop training; monitored the logs; reviewed the code; verified
the visualizations and results; and wrote the rough draft and design of the report.

**AI (Claude Code, Anthropic, model Claude Opus 5.5)** was used primarily for:
implementing code (the DSMLP batch scripts in `scripts/`, `train_mnist.py`, the
snapshot-FID and plotting scripts); running and monitoring the experiments (the
CIFAR-10 notebooks and EDM training on DSMLP, MNIST training locally); debugging;
supplementing documentation (this README, `notes.md`); literature search and
reference checking; drafting and editing the report and porting it to LaTeX; and
explaining the methods to the author. The report's appendix ("AI Use") lists the
prompts and how the outputs were checked.

## References

- [Course DSMLP lesson](https://dsc-capstone.org/2026-27/lessons/01/) and [Q1 project requirements](https://dsc-capstone.org/2026-27/assignments/projects/q1/)
- [NA-RFM paper](https://arxiv.org/abs/2602.11395) and [code](https://github.com/isotrivial/na-rfm); [Training-Free-Guidance](https://github.com/YWolfeee/Training-Free-Guidance)
- [EDM paper](https://arxiv.org/abs/2206.00364) and [source](https://github.com/NVlabs/edm)
- [CIFAR-10 data](https://huggingface.co/datasets/uoft-cs/cifar10) and [classifiers](https://github.com/chenyaofo/pytorch-cifar-models)
- [UCSD container launch guide](https://support.ucsd.edu/services?id=kb_article_view&sysparm_article=KB0032269)
- [Checkpoint Report](https://drive.google.com/file/d/1g770Y5qUykiv7fV8qXJDeAzsil7pHX60/view?usp=sharing)
