Ego-Motion-Conditioned Deblurring via Physics-Unrolled Networks
EE 5561 Fall 2026 final project, Team Occipital (Deepti Jobi, Yun (Riley) Zong)
==============================================================================

This folder contains all the code that produces the results in our final report:
TartanAir download, blur synthesis, the blur operator and its adjoint, the models,
training, evaluation and every analysis, table and figure. All paths are relative to
this folder, so it can be placed anywhere. All scripts are run from the deblur/ folder.

Contents
--------
  README.md               this file
  requirements.txt        Python packages and versions
  demo.py                 inference demo on 3 bundled test images (no dataset needed)
  demo_data/              3 test samples (japanesealley, T = 0.25 / 0.5 / 1.0): blurry
                          image, sharp target and metadata (v, omega, T, depth, K)
  deblur/                 all source code (described below)
  tools/export_weights.py strips optimizer state from checkpoints (how we made the
                          shared weight files)
  aicr/                   Slurm scripts we used on a GPU cluster (paths inside are specific
                          to that cluster; not needed to reproduce anything), and
                          aicr/download_tartanair.py, which downloads the TartanAir zips
  runs/                   put the trained weights here (runs/<model>/best.pt), see below
  outputs/                CSVs and text results are written here
  (created by the scripts: data/, data_zips/, synth/, preds/, figs/)

Source files (deblur/)
----------------------
  Data and physics
    velocities.py         camera poses (NED -> optical frame) and velocities v, omega
    flow_test.py          checks the geometry: flow predicted from depth + poses vs
                          TartanAir ground-truth flow (needs the optional flow zips)
    blur.py               blur model in NumPy (used by the synthesis)
    synthesize.py         builds the dataset: blurry / sharp pairs + metadata, split by
                          trajectory and environment (train / val / test)
    check_data.py, check_blur.py   sanity checks of the raw data and of the blur strength
  Models and training
    model.py              blur operator A (warp-and-average, N = 8 sub-exposures), its
                          adjoint A^T (custom autograd), the unrolled network ("ours"), the
                          motion field input, NAFNet+motion, the hybrid ("ours_motion")
    nafnet.py             NAFNet (Chen et al. 2022), used as baseline and as our denoiser
    train.py              training (L1 loss, AdamW, cosine LR, mixed precision) and
                          prediction (--predict writes preds/<run>/test/...)
  Evaluation and analysis (each writes CSV files; see "Reproducing the paper")
    evaluation.py         PSNR / SSIM per test image  -> outputs/eval_test.csv
    summarize_results.py  main table, seed mean +- std, paired bootstrap CIs
    classical_baseline.py SART and Richardson-Lucy with the same operator A (no learning)
    metrics_extra.py      LPIPS, SSIM variants (Y channel, Gaussian window), brightness bias
    evaluate_robust.py    robustness to perturbed metadata (motion / depth noise and scale)
    analyze_regions.py    PSNR on edge vs flat regions, PSNR by blur strength
    analyze_more.py       depth-edge (occlusion) regions, frequency bands, block bootstrap
    analyze_steps.py      parameters / FLOPs / run time; PSNR after every unrolled step;
                          changing the number of unrolled steps at test time
    analyze_physics.py    Richardson-Lucy under perturbed metadata; operator with a
                          different number of sub-exposures N at test time
    make_figures.py       all figures of the report -> figs/*.pdf

Environment
-----------
  Python 3.13, PyTorch with CUDA (we used CUDA 12.8 builds), packages in requirements.txt:
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
      pip install -r requirements.txt
  Hardware: one NVIDIA GPU. Inference and evaluation need < 1 GB of GPU memory; training
  the width-16 models needs about 1.3 GB at batch size 4 (it ran on a 4 GB laptop GPU).
  We used an RTX 3060 Laptop (4 GB), an RTX 5060 Ti (16 GB) and B200 / RTX PRO 6000 GPUs on
  a Slurm cluster. The demo also runs on a CPU. Disk: 16 GB for the TartanAir zips, 57 GB
  unpacked, 2.6 GB for the synthesized dataset.

1. Quick start: demo with trained weights (about 1 minute)
-----------------------------------------------------------
  Download the trained weights from Hugging Face
      https://huggingface.co/Riely122/ego-motion-deblur
  (hf download Riely122/ego-motion-deblur --include "weights/*" --local-dir hf
   then mv hf/weights runs) so that the files are runs/<model>/best.pt. Then
      python demo.py                   # nafnet, nafnet_motion, ours on the 3 demo images
      python demo.py --models ours ours_K8 nafnet_motion_w32 --cpu
  It prints PSNR / SSIM (identical to the per-image values in our evaluation) and writes
  demo_output.png (crops: blurry | each model | sharp).

  Weight folders (runs/<model>), all trained for 30k iterations on the same data:
      nafnet, nafnet_s1, nafnet_s2                   NAFNet w16 (image only), seeds 0/1/2
      nafnet_motion, nafnet_motion_s1, _s2           NAFNet+motion w16 (physics as input)
      ours, ours_s1, ours_s2                         unrolled network, K = 5, w16
      ours_K3, ours_K8                               unrolled, K = 3 / 8
      nafnet_w32, nafnet_motion_w32, ours_w32        width 32 (7.9M parameters)
      ours_motion                                    hybrid: unrolled + motion input
      ours_aug, nafnet_motion_aug                    trained with perturbed metadata
  The folder name is what train.py names a run from its options, so the commands below
  find them without extra arguments.

2. Data
-------
  a) Download TartanAir V1 (Hard difficulty, left camera, images + depth) for the five
     environments we use (office, hospital, carwelding, abandonedfactory, japanesealley),
     about 16 GB, from the public AirLab server:
         python aicr/download_tartanair.py .
     This writes data_zips/ and unpacks to data/<env>/Hard/P*/{image_left,depth_left,
     pose_left.txt}. (TartanAir: https://theairlab.org/tartanair-dataset/)
  b) Synthesize the blurry dataset (about 1 hour on one GPU; seeded per sample):
         cd deblur
         python synthesize.py
     -> synth/{train,val,test}/..., 1,401 train / 273 val / 1,017 test samples.
     Test = environment japanesealley (never seen in training), 339 frames x 3 exposures.
  c) Optional checks: python check_data.py ; python check_blur.py ; python model.py
     (operator vs NumPy reference and adjoint test). flow_test.py additionally needs the
     TartanAir flow zip of office/Hard/P000 unpacked into data/office/Hard/P000/flow/.

3. Training (optional: skip it by using the shared weights)
------------------------------------------------------------
  From deblur/. Each command trains for 30k iterations (batch 4, 256 x 256 crops) and
  keeps the checkpoint with the best validation PSNR in runs/<run>/best.pt; --preload keeps
  the dataset in RAM (about 4 GB). A stopped run resumes from runs/<run>/last.pt.
      python train.py --model nafnet --preload                    # ~1 h on an RTX 5060 Ti
      python train.py --model nafnet_motion --preload             # ~1 h
      python train.py --model ours --preload                      # ~3.5 h (7.6 h on a 4 GB laptop GPU, 2.5 h on a B200)
      python train.py --model ours --seed 1 --preload             # seeds: add --seed 1 / --seed 2 to any model
      python train.py --model ours --steps 3 --preload            # ours_K3 (--steps 8 -> ours_K8)
      python train.py --model nafnet --width 32 --preload         # nafnet_w32 (also nafnet_motion, ours)
      python train.py --model ours_motion --preload               # hybrid
      python train.py --model ours --meta-noise --preload         # ours_aug (also nafnet_motion)
  Quick check that everything runs (300 iterations, a few minutes): add --quick.
  Results vary slightly between GPUs and runs (non-deterministic CUDA kernels); the
  spread over three seeds is reported in the paper (about 0.1 dB).

4. Reproducing the paper (from deblur/, after steps 1-2)
----------------------------------------------------------
  a) Test predictions for every model (~1-2 min each on a GPU):
         python train.py --model ours --predict          # same options as for training,
         python train.py --model ours --seed 1 --predict # e.g. --width 32, --steps 8, ...
     -> preds/<run>/test/...  (or loop over the run names in runs/)
  b) Main results table (PSNR / SSIM by exposure, seed mean +- std, paired bootstrap CIs):
         python evaluation.py --models nafnet nafnet_s1 nafnet_s2 nafnet_motion nafnet_motion_s1 nafnet_motion_s2 ours ours_s1 ours_s2 ours_K3 ours_K8 nafnet_w32 nafnet_motion_w32 ours_w32 ours_motion ours_aug nafnet_motion_aug
         python summarize_results.py
     (~2.5 min per model on CPU) -> outputs/eval_test.csv, outputs/summary_test.txt
  c) Classical baselines (SART, Richardson-Lucy, 100 iterations per image; count chosen on val):
         python classical_baseline.py               -> outputs/classical_{val,test}.csv
  d) LPIPS and SSIM variants (~30 min, GPU for LPIPS):
         python metrics_extra.py --models nafnet nafnet_motion ours ours_K8 ours_K3 nafnet_w32 nafnet_motion_w32 ours_w32 ours_motion
  e) Robustness to metadata errors (~1.5 min per model and condition on a GPU):
         python evaluate_robust.py --runs ours nafnet_motion ours_w32 nafnet_motion_w32 ours_aug nafnet_motion_aug --conditions clean zero_motion motion_noise_0.1 motion_noise_0.2 motion_noise_0.5 motion_scale_0.8 motion_scale_1.25 depth_scale_0.5 depth_scale_2.0 depth_noise_0.3 depth_lowres_8 depth_lowres_32 --out ../outputs/final/robust_test.csv
         python analyze_physics.py --rl-robust --op-n 4 8 16 32 --run ours
  f) Error analysis by region, blur strength, depth edges, frequency band; block bootstrap
     (CPU, ~10 min each):
         python analyze_regions.py --models nafnet nafnet_motion ours ours_K8 nafnet_w32 nafnet_motion_w32 ours_w32
         python analyze_more.py --models nafnet nafnet_motion ours ours_K8 nafnet_motion_w32 ours_w32 ours_motion
  g) Cost (parameters, FLOPs, time per image), per-step PSNR, test-time number of steps:
         python analyze_steps.py --cost --runs nafnet nafnet_motion ours ours_K8 nafnet_w32 nafnet_motion_w32 ours_w32 ours_motion
         python analyze_steps.py --steps --test-k 3 4 5 6 8 10 15 20 --runs ours
         python analyze_steps.py --steps --test-k 5 8 12 --runs ours_K8
  h) Figures:
         python make_figures.py                     -> figs/*.pdf
  Outputs of e)-g) go to outputs/final/; every script prints its table as well.

Notes
-----
  * Metrics: PSNR / SSIM on 8-bit sRGB images against the rendered sharp frame (same gain
    as the blurry input), ignoring a 32 px border (warp padding). Same code in all scripts.
  * The operator in the network is simpler than the synthesis on purpose (8 vs 64
    sub-exposures, constant velocity vs the true trajectory, no noise or saturation).
  * The aicr/ scripts show how we ran the long jobs (Slurm, one GPU per job). They are
    not needed; every command above runs on a single local GPU.
  * NAFNet code follows the official implementation (https://github.com/megvii-research/NAFNet).
