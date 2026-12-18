Ego-Motion-Conditioned Deblurring via Physics-Unrolled Networks
EE 5561 Fall 2026 final project, Team Occipital (Deepti Jobi, Yun (Riley) Zong)
==============================================================================

Code for our final project: data download, blur synthesis, the blur operator, the
models, training, evaluation, and the scripts for the tables and figures. Paths are
relative to this folder. Run the scripts from deblur/.

Contents
--------
  README.md            this file
  requirements.txt     python packages
  demo.py              demo on 3 test images (doesn't need the dataset)
  demo_data/           the 3 test samples (japanesealley, T = 0.25, 0.5, 1.0) with
                       blurry image, sharp image and metadata (v, omega, T, depth, K)
  deblur/              source code, see below
  tools/download_tartanair.py   downloads and unzips TartanAir
  tools/export_weights.py       removes optimizer state from checkpoints
  runs/                trained weights go here (runs/<model>/best.pt)
  outputs/             results (csv / txt)
  The scripts also create data/, data_zips/, synth/, preds/ and figs/.

deblur/
-------
  velocities.py          camera velocities v, omega from TartanAir poses (NED to camera frame)
  flow_test.py           checks our geometry against TartanAir's ground-truth optical flow
                         (needs the flow zip, not downloaded by default)
  blur.py                numpy blur model used to make the dataset
  synthesize.py          makes the blurry/sharp dataset and the train/val/test split
  check_data.py, check_blur.py   quick checks on the raw data and blur size
  model.py               blur operator A and its adjoint, our unrolled network ("ours"),
                         NAFNet+motion, and the hybrid ("ours_motion")
  nafnet.py              NAFNet (Chen et al. 2022), baseline and our denoiser
  train.py               training and prediction (--predict)
  evaluation.py          PSNR / SSIM for each test image
  summarize_results.py   main table with seed mean/std and bootstrap CIs
  classical_baseline.py  SART and Richardson-Lucy using the same operator A
  metrics_extra.py       LPIPS and other SSIM versions
  evaluate_robust.py     test with noisy / wrong metadata
  analyze_regions.py     PSNR on edges vs flat areas and by blur size
  analyze_more.py        depth edges, frequency bands, block bootstrap
  analyze_steps.py       cost (params, FLOPs, time) and PSNR per unrolled step
  analyze_physics.py     Richardson-Lucy with noisy metadata, changing N at test time
  make_figures.py        report figures (figs/*.pdf)

Setup
-----
  We used Python 3.13 and PyTorch with CUDA 12.8:
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
      pip install -r requirements.txt
  One GPU is enough. Testing needs under 1 GB of GPU memory and training the width-16
  models needs about 1.3 GB, so a 4 GB laptop GPU works. The demo also runs on CPU.
  Disk space: 16 GB for the zips, 57 GB unzipped, 2.6 GB for the synthesized dataset.

1. Demo (about 1 minute)
------------------------
  Get the weights from https://huggingface.co/Riely122/ego-motion-deblur :
      hf download Riely122/ego-motion-deblur --include "weights/*" --local-dir hf
      mv hf/weights runs
  Then:
      python demo.py                   # nafnet, nafnet_motion, ours
      python demo.py --models ours ours_K8 nafnet_motion_w32 --cpu
  It prints PSNR / SSIM for each image and saves demo_output.png
  (blurry | each model | sharp).

  Models in runs/ (all trained 30k iterations on the same data):
      nafnet, nafnet_s1, nafnet_s2                NAFNet w16, image only, seeds 0/1/2
      nafnet_motion, nafnet_motion_s1, _s2        NAFNet w16 + motion field input
      ours, ours_s1, ours_s2                      unrolled network, K = 5, w16
      ours_K3, ours_K8                            unrolled, K = 3 and 8
      nafnet_w32, nafnet_motion_w32, ours_w32     width 32 (7.9M params)
      ours_motion                                 hybrid: unrolled + motion input
      ours_aug, nafnet_motion_aug                 trained with noisy metadata
  These are the names train.py gives each run, so the commands below find them.

2. Data
-------
  a) Download TartanAir V1 (Hard, left camera, image + depth) for office, hospital,
     carwelding, abandonedfactory and japanesealley (about 16 GB):
         python tools/download_tartanair.py .
     Files end up in data/<env>/Hard/P*/. (https://theairlab.org/tartanair-dataset/)
  b) Make the blurry dataset (about 1 hour on a GPU):
         cd deblur
         python synthesize.py
     This gives synth/{train,val,test}: 1401 train, 273 val, 1017 test samples.
     The test set is japanesealley, which is never used in training (339 frames x 3 exposures).
  c) Optional checks: python check_data.py ; python check_blur.py ; python model.py
     For flow_test.py, unzip the TartanAir flow for office/Hard/P000 into
     data/office/Hard/P000/flow/ first.

3. Training (optional, you can use our weights instead)
--------------------------------------------------------
  Run from deblur/. Every run is 30k iterations, batch 4, 256x256 crops. The best
  checkpoint on val is saved to runs/<run>/best.pt, and an interrupted run continues
  from runs/<run>/last.pt. --preload loads the dataset into RAM (about 4 GB).
      python train.py --model nafnet --preload                    # ~1 h on an RTX 5060 Ti
      python train.py --model nafnet_motion --preload             # ~1 h
      python train.py --model ours --preload                      # ~3.5 h
      python train.py --model ours --seed 1 --preload             # other seeds: --seed 1 / 2
      python train.py --model ours --steps 3 --preload            # ours_K3 (--steps 8 for ours_K8)
      python train.py --model nafnet --width 32 --preload         # nafnet_w32, same for the others
      python train.py --model ours_motion --preload               # hybrid
      python train.py --model ours --meta-noise --preload         # ours_aug (also nafnet_motion)
  Add --quick to just check that it runs (300 iterations).
  Numbers change a little between GPUs and runs; across seeds it was about 0.1 dB.

4. Reproducing our results (from deblur/, after 1 and 2)
---------------------------------------------------------
  a) Predictions on the test set (1-2 min per model on GPU), same options as training:
         python train.py --model ours --predict
         python train.py --model ours --seed 1 --predict
     Output goes to preds/<run>/test/.
  b) Main table:
         python evaluation.py --models nafnet nafnet_s1 nafnet_s2 nafnet_motion nafnet_motion_s1 nafnet_motion_s2 ours ours_s1 ours_s2 ours_K3 ours_K8 nafnet_w32 nafnet_motion_w32 ours_w32 ours_motion ours_aug nafnet_motion_aug
         python summarize_results.py
     (about 2.5 min per model on CPU) -> outputs/eval_test.csv, outputs/summary_test.txt
  c) Classical baselines (100 iterations, picked on val):
         python classical_baseline.py               -> outputs/classical_{val,test}.csv
  d) LPIPS and SSIM variants (~30 min):
         python metrics_extra.py --models nafnet nafnet_motion ours ours_K8 ours_K3 nafnet_w32 nafnet_motion_w32 ours_w32 ours_motion
  e) Metadata robustness:
         python evaluate_robust.py --runs ours nafnet_motion ours_w32 nafnet_motion_w32 ours_aug nafnet_motion_aug --conditions clean zero_motion motion_noise_0.1 motion_noise_0.2 motion_noise_0.5 motion_scale_0.8 motion_scale_1.25 depth_scale_0.5 depth_scale_2.0 depth_noise_0.3 depth_lowres_8 depth_lowres_32 --out ../outputs/final/robust_test.csv
         python analyze_physics.py --rl-robust --op-n 4 8 16 32 --run ours
  f) Error analysis (CPU, ~10 min each):
         python analyze_regions.py --models nafnet nafnet_motion ours ours_K8 nafnet_w32 nafnet_motion_w32 ours_w32
         python analyze_more.py --models nafnet nafnet_motion ours ours_K8 nafnet_motion_w32 ours_w32 ours_motion
  g) Cost and number of steps:
         python analyze_steps.py --cost --runs nafnet nafnet_motion ours ours_K8 nafnet_w32 nafnet_motion_w32 ours_w32 ours_motion
         python analyze_steps.py --steps --test-k 3 4 5 6 8 10 15 20 --runs ours
         python analyze_steps.py --steps --test-k 5 8 12 --runs ours_K8
  h) Figures:
         python make_figures.py                     -> figs/*.pdf
  e) to g) write to outputs/final/ and also print their tables.

Notes
-----
  * PSNR / SSIM are computed on 8-bit sRGB images, without a 32 px border (padding from
    the warp).
  * The operator inside the network is simpler than the one used to make the data
    (8 vs 64 sub-exposures, constant velocity, no noise or saturation).
  * NAFNet code is based on https://github.com/megvii-research/NAFNet.
