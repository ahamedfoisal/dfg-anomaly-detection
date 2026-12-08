# Controlled adaptation comparisons

Completed **825 runs, 24,750 rounds, and 165 matched dataset/generator/seed groups**. All saved payloads and control invariants passed validation.

The study uses Clearscope, aPascal, and AID362; candidate, GAN-style, and diffusion-style generators; seeds 42–46; 30 rounds; inspection budget 9; and 13 generated positives against 512 benign rows per round. Every base detector is fitted once. Defender adaptation means ensemble-weight learning.

## Controls

| Condition | Generator feedback/adaptation | Ensemble weight learning | Similarity reranking |
|---|---|---|---|
| Full | Enabled | Enabled | Enabled |
| Frozen generator | Disabled after identical initialization | Enabled | Enabled |
| Frozen weights | Enabled | Disabled | Enabled |
| Both frozen | Disabled after identical initialization | Disabled | Enabled |
| No similarity | Enabled | Enabled | Disabled |

Frozen generators continue drawing fresh samples from their initial distribution. For candidate sampling, freezing also disables summary-conditioned proposals and surrogate-guided selection. Current-round similarity remains active in both-frozen controls. The surrogate is fitted in every condition, but frozen generators do not consume it.

Matched controls use identical initialization, benign batches, per-round generation randomness, and per-round adaptation randomness. Frozen-generator and both-frozen runs have identical generated rows throughout, allowing a direct weight-learning comparison on the same payloads. Updates omitted in one condition cannot shift another round's random draws.

## Observed inspection recall

Mean original inspection recall across five seeds, in percent. The inspection ceiling is 9/13 = 69.23%.

| Dataset | Generator | Full | Frozen generator | Frozen weights | Both frozen | No similarity |
|---|---|---:|---:|---:|---:|---:|
| AID362 | Candidate | 10.21 | 44.46 | 1.85 | 31.08 | 8.82 |
| AID362 | Diffusion-style | 1.49 | 0.05 | 0.36 | 0.05 | 0.92 |
| AID362 | GAN-style | 0.10 | 0.00 | 0.05 | 0.00 | 0.05 |
| aPascal | Candidate | 57.18 | 66.51 | 15.23 | 46.67 | 50.36 |
| aPascal | Diffusion-style | 45.08 | 2.87 | 2.36 | 0.36 | 29.74 |
| aPascal | GAN-style | 55.33 | 0.00 | 3.74 | 0.00 | 50.26 |
| CelebA-bald | Candidate | 15.49 | 56.00 | 2.15 | 46.56 | 9.03 |
| CelebA-bald | Diffusion-style | 1.38 | 8.10 | 0.41 | 4.41 | 0.92 |
| CelebA-bald | GAN-style | 1.54 | 0.00 | 0.62 | 0.00 | 0.97 |
| CICIoMT2024 | Candidate | 67.23 | 68.92 | 36.46 | 68.56 | 66.46 |
| CICIoMT2024 | Diffusion-style | 54.10 | 10.56 | 7.44 | 1.13 | 46.46 |
| CICIoMT2024 | GAN-style | 57.08 | 13.03 | 13.95 | 0.21 | 51.28 |
| Clearscope | Candidate | 68.31 | 68.51 | 65.85 | 67.13 | 68.21 |
| Clearscope | Diffusion-style | 67.28 | 66.92 | 63.28 | 55.95 | 67.85 |
| Clearscope | GAN-style | 67.13 | 67.44 | 60.56 | 55.49 | 65.33 |
| Covertype | Candidate | 33.18 | 68.26 | 5.13 | 68.05 | 22.26 |
| Covertype | Diffusion-style | 15.74 | 35.23 | 2.51 | 25.85 | 8.77 |
| Covertype | GAN-style | 34.10 | 32.72 | 4.41 | 18.72 | 20.31 |
| KDD-probe | Candidate | 66.72 | 69.23 | 52.10 | 69.23 | 66.51 |
| KDD-probe | Diffusion-style | 41.85 | 65.90 | 12.56 | 65.49 | 33.28 |
| KDD-probe | GAN-style | 48.62 | 69.23 | 14.67 | 69.23 | 52.67 |
| KDD-U2R | Candidate | 64.46 | 69.23 | 44.77 | 69.23 | 64.31 |
| KDD-U2R | Diffusion-style | 44.26 | 56.72 | 16.10 | 53.64 | 32.82 |
| KDD-U2R | GAN-style | 39.49 | 69.23 | 15.54 | 69.23 | 42.00 |
| Monkeypox | Candidate | 0.87 | 29.08 | 0.87 | 29.54 | 0.87 |
| Monkeypox | Diffusion-style | 0.36 | 8.00 | 0.36 | 8.36 | 0.36 |
| Monkeypox | GAN-style | 0.05 | 0.00 | 0.10 | 0.00 | 0.36 |
| Reuters-corn | Candidate | 68.77 | 69.23 | 68.31 | 69.23 | 68.67 |
| Reuters-corn | Diffusion-style | 68.36 | 66.00 | 68.26 | 60.67 | 67.64 |
| Reuters-corn | GAN-style | 66.72 | 61.85 | 62.26 | 52.41 | 65.59 |
| StreamSpot | Candidate | 69.23 | 69.23 | 69.23 | 69.23 | 69.23 |
| StreamSpot | Diffusion-style | 65.13 | 69.23 | 59.08 | 69.23 | 64.82 |
| StreamSpot | GAN-style | 65.79 | 69.23 | 63.08 | 69.23 | 62.77 |

## Paired results

The primary endpoint is original inspection recall averaged over all 30 rounds. Each interval uses five paired seed-level differences (Student-t, 95%); rounds are not treated as independent replications. Last-ten-round estimates are secondary and are supplied in the CSVs. Rates below are percentage-point differences; nDCG differences are multiplied by 100.

### Weight learning on a fixed generator

Frozen-generator minus both-frozen inspection recall. Positive values favor weight learning.

| Dataset | Generator | Paired difference | 95% interval |
|---|---|---:|---:|
| AID362 | Candidate | +13.38 | [+10.70, +16.07] |
| AID362 | Diffusion-style | +0.00 | [+0.00, +0.00] |
| AID362 | GAN-style | +0.00 | [+0.00, +0.00] |
| aPascal | Candidate | +19.85 | [+18.34, +21.35] |
| aPascal | Diffusion-style | +2.51 | [-1.80, +6.82] |
| aPascal | GAN-style | +0.00 | [+0.00, +0.00] |
| CelebA-bald | Candidate | +9.44 | [+8.44, +10.43] |
| CelebA-bald | Diffusion-style | +3.69 | [+0.63, +6.75] |
| CelebA-bald | GAN-style | +0.00 | [+0.00, +0.00] |
| CICIoMT2024 | Candidate | +0.36 | [-0.26, +0.98] |
| CICIoMT2024 | Diffusion-style | +9.44 | [+3.07, +15.80] |
| CICIoMT2024 | GAN-style | +12.82 | [-9.43, +35.07] |
| Clearscope | Candidate | +1.38 | [+0.55, +2.21] |
| Clearscope | Diffusion-style | +10.97 | [+7.33, +14.61] |
| Clearscope | GAN-style | +11.95 | [+10.02, +13.88] |
| Covertype | Candidate | +0.21 | [-0.27, +0.68] |
| Covertype | Diffusion-style | +9.38 | [-1.79, +20.56] |
| Covertype | GAN-style | +14.00 | [+1.86, +26.14] |
| KDD-probe | Candidate | +0.00 | [+0.00, +0.00] |
| KDD-probe | Diffusion-style | +0.41 | [-0.12, +0.94] |
| KDD-probe | GAN-style | +0.00 | [+0.00, +0.00] |
| KDD-U2R | Candidate | +0.00 | [+0.00, +0.00] |
| KDD-U2R | Diffusion-style | +3.08 | [-2.27, +8.43] |
| KDD-U2R | GAN-style | +0.00 | [+0.00, +0.00] |
| Monkeypox | Candidate | -0.46 | [-1.29, +0.36] |
| Monkeypox | Diffusion-style | -0.36 | [-0.89, +0.17] |
| Monkeypox | GAN-style | +0.00 | [+0.00, +0.00] |
| Reuters-corn | Candidate | +0.00 | [+0.00, +0.00] |
| Reuters-corn | Diffusion-style | +5.33 | [+3.82, +6.85] |
| Reuters-corn | GAN-style | +9.44 | [+4.06, +14.81] |
| StreamSpot | Candidate | +0.00 | [+0.00, +0.00] |
| StreamSpot | Diffusion-style | +0.00 | [+0.00, +0.00] |
| StreamSpot | GAN-style | +0.00 | [+0.00, +0.00] |

Intervals lie entirely above zero in 11/33 settings, entirely below zero in 0/33, and include zero in 22.

### Generator adaptation against fixed weights

Frozen-weights minus both-frozen inspection escape rate. Positive values mean adaptive generation escaped inspection more often.

| Dataset | Generator | Paired difference | 95% interval |
|---|---|---:|---:|
| AID362 | Candidate | +29.23 | [+27.61, +30.85] |
| AID362 | Diffusion-style | -0.31 | [-1.16, +0.55] |
| AID362 | GAN-style | -0.05 | [-0.19, +0.09] |
| aPascal | Candidate | +31.44 | [+30.11, +32.76] |
| aPascal | Diffusion-style | -2.00 | [-5.29, +1.29] |
| aPascal | GAN-style | -3.74 | [-6.92, -0.57] |
| CelebA-bald | Candidate | +44.41 | [+42.80, +46.02] |
| CelebA-bald | Diffusion-style | +4.00 | [+2.06, +5.94] |
| CelebA-bald | GAN-style | -0.62 | [-1.38, +0.15] |
| CICIoMT2024 | Candidate | +32.10 | [+29.02, +35.18] |
| CICIoMT2024 | Diffusion-style | -6.31 | [-11.62, -0.99] |
| CICIoMT2024 | GAN-style | -13.74 | [-19.89, -7.60] |
| Clearscope | Candidate | +1.28 | [+0.78, +1.79] |
| Clearscope | Diffusion-style | -7.33 | [-11.93, -2.74] |
| Clearscope | GAN-style | -5.08 | [-7.07, -3.08] |
| Covertype | Candidate | +62.92 | [+61.60, +64.25] |
| Covertype | Diffusion-style | +23.33 | [+14.31, +32.36] |
| Covertype | GAN-style | +14.31 | [-0.65, +29.27] |
| KDD-probe | Candidate | +17.13 | [+14.26, +20.00] |
| KDD-probe | Diffusion-style | +52.92 | [+47.84, +58.01] |
| KDD-probe | GAN-style | +54.56 | [+49.76, +59.37] |
| KDD-U2R | Candidate | +24.46 | [+23.10, +25.82] |
| KDD-U2R | Diffusion-style | +37.54 | [+24.96, +50.12] |
| KDD-U2R | GAN-style | +53.69 | [+51.54, +55.85] |
| Monkeypox | Candidate | +28.67 | [+25.31, +32.02] |
| Monkeypox | Diffusion-style | +8.00 | [+6.87, +9.13] |
| Monkeypox | GAN-style | -0.10 | [-0.39, +0.18] |
| Reuters-corn | Candidate | +0.92 | [+0.23, +1.62] |
| Reuters-corn | Diffusion-style | -7.59 | [-10.03, -5.15] |
| Reuters-corn | GAN-style | -9.85 | [-19.53, -0.16] |
| StreamSpot | Candidate | +0.00 | [+0.00, +0.00] |
| StreamSpot | Diffusion-style | +10.15 | [+7.57, +12.74] |
| StreamSpot | GAN-style | +6.15 | [+4.75, +7.56] |

Intervals lie entirely above zero in 19/33 settings, entirely below zero in 7/33, and include zero in 7.

### Similarity in the complete interaction

Full minus no-similarity post-feedback nDCG. This includes downstream changes to the adaptive generator, as well as immediate reranking.

| Dataset | Generator | Paired difference | 95% interval |
|---|---|---:|---:|
| AID362 | Candidate | +12.87 | [+4.84, +20.90] |
| AID362 | Diffusion-style | +2.50 | [-4.44, +9.44] |
| AID362 | GAN-style | +0.38 | [-0.68, +1.44] |
| aPascal | Candidate | +10.74 | [+8.69, +12.79] |
| aPascal | Diffusion-style | +25.21 | [-2.02, +52.43] |
| aPascal | GAN-style | +9.01 | [-0.78, +18.79] |
| CelebA-bald | Candidate | +16.88 | [+12.70, +21.06] |
| CelebA-bald | Diffusion-style | +1.55 | [-2.02, +5.13] |
| CelebA-bald | GAN-style | +2.40 | [-0.01, +4.82] |
| CICIoMT2024 | Candidate | +1.93 | [+1.13, +2.74] |
| CICIoMT2024 | Diffusion-style | +16.34 | [+10.00, +22.69] |
| CICIoMT2024 | GAN-style | +11.26 | [+4.75, +17.77] |
| Clearscope | Candidate | +0.36 | [+0.10, +0.62] |
| Clearscope | Diffusion-style | +1.35 | [+0.67, +2.04] |
| Clearscope | GAN-style | +3.27 | [+1.94, +4.61] |
| Covertype | Candidate | +21.50 | [+9.77, +33.23] |
| Covertype | Diffusion-style | +14.73 | [-24.46, +53.92] |
| Covertype | GAN-style | +27.32 | [+3.39, +51.25] |
| KDD-probe | Candidate | +1.10 | [+0.10, +2.10] |
| KDD-probe | Diffusion-style | +16.59 | [+1.58, +31.59] |
| KDD-probe | GAN-style | -3.46 | [-10.70, +3.78] |
| KDD-U2R | Candidate | +1.30 | [-0.64, +3.23] |
| KDD-U2R | Diffusion-style | +19.10 | [-4.13, +42.33] |
| KDD-U2R | GAN-style | -0.44 | [-8.16, +7.28] |
| Monkeypox | Candidate | +0.15 | [-0.06, +0.37] |
| Monkeypox | Diffusion-style | +0.07 | [-0.07, +0.21] |
| Monkeypox | GAN-style | -0.88 | [-3.33, +1.57] |
| Reuters-corn | Candidate | +0.36 | [-0.13, +0.85] |
| Reuters-corn | Diffusion-style | +2.57 | [+0.06, +5.07] |
| Reuters-corn | GAN-style | +4.52 | [+0.39, +8.64] |
| StreamSpot | Candidate | +0.00 | [+0.00, +0.00] |
| StreamSpot | Diffusion-style | +2.55 | [+1.08, +4.01] |
| StreamSpot | GAN-style | +4.19 | [+1.14, +7.25] |

Intervals lie entirely above zero in 17/33 settings, entirely below zero in 0/33, and include zero in 16.

### Weight learning with an adaptive generator

Full minus frozen-weights inspection recall. Positive values favor weight learning when generator adaptation remains enabled.

| Dataset | Generator | Paired difference | 95% interval |
|---|---|---:|---:|
| AID362 | Candidate | +8.36 | [+2.60, +14.11] |
| AID362 | Diffusion-style | +1.13 | [-2.00, +4.26] |
| AID362 | GAN-style | +0.05 | [-0.09, +0.19] |
| aPascal | Candidate | +41.95 | [+38.21, +45.69] |
| aPascal | Diffusion-style | +42.72 | [+12.43, +73.01] |
| aPascal | GAN-style | +51.59 | [+41.59, +61.59] |
| CelebA-bald | Candidate | +13.33 | [+12.10, +14.57] |
| CelebA-bald | Diffusion-style | +0.97 | [-1.73, +3.68] |
| CelebA-bald | GAN-style | +0.92 | [-0.10, +1.94] |
| CICIoMT2024 | Candidate | +30.77 | [+27.37, +34.17] |
| CICIoMT2024 | Diffusion-style | +46.67 | [+41.01, +52.33] |
| CICIoMT2024 | GAN-style | +43.13 | [+38.09, +48.17] |
| Clearscope | Candidate | +2.46 | [+1.69, +3.23] |
| Clearscope | Diffusion-style | +4.00 | [+2.70, +5.30] |
| Clearscope | GAN-style | +6.56 | [+4.40, +8.73] |
| Covertype | Candidate | +28.05 | [+21.29, +34.81] |
| Covertype | Diffusion-style | +13.23 | [-2.53, +28.99] |
| Covertype | GAN-style | +29.69 | [+22.40, +36.99] |
| KDD-probe | Candidate | +14.62 | [+12.09, +17.14] |
| KDD-probe | Diffusion-style | +29.28 | [+20.52, +38.05] |
| KDD-probe | GAN-style | +33.95 | [+28.79, +39.11] |
| KDD-U2R | Candidate | +19.69 | [+17.60, +21.78] |
| KDD-U2R | Diffusion-style | +28.15 | [+19.46, +36.85] |
| KDD-U2R | GAN-style | +23.95 | [+12.46, +35.43] |
| Monkeypox | Candidate | +0.00 | [+0.00, +0.00] |
| Monkeypox | Diffusion-style | +0.00 | [+0.00, +0.00] |
| Monkeypox | GAN-style | -0.05 | [-0.19, +0.09] |
| Reuters-corn | Candidate | +0.46 | [-0.01, +0.93] |
| Reuters-corn | Diffusion-style | +0.10 | [-0.59, +0.80] |
| Reuters-corn | GAN-style | +4.46 | [-1.15, +10.07] |
| StreamSpot | Candidate | +0.00 | [+0.00, +0.00] |
| StreamSpot | Diffusion-style | +6.05 | [+3.65, +8.45] |
| StreamSpot | GAN-style | +2.72 | [+1.18, +4.25] |

Intervals lie entirely above zero in 21/33 settings, entirely below zero in 0/33, and include zero in 12.

### Generator adaptation against adaptive weights

Full minus frozen-generator inspection escape rate. Positive values favor the generator; negative values favor the defender. Defender learning may respond to the changed generated samples.

| Dataset | Generator | Paired difference | 95% interval |
|---|---|---:|---:|
| AID362 | Candidate | +34.26 | [+30.96, +37.55] |
| AID362 | Diffusion-style | -1.44 | [-5.42, +2.55] |
| AID362 | GAN-style | -0.10 | [-0.39, +0.18] |
| aPascal | Candidate | +9.33 | [+6.50, +12.17] |
| aPascal | Diffusion-style | -42.21 | [-76.75, -7.66] |
| aPascal | GAN-style | -55.33 | [-63.44, -47.22] |
| CelebA-bald | Candidate | +40.51 | [+37.86, +43.17] |
| CelebA-bald | Diffusion-style | +6.72 | [+3.76, +9.67] |
| CelebA-bald | GAN-style | -1.54 | [-3.27, +0.19] |
| CICIoMT2024 | Candidate | +1.69 | [+1.33, +2.06] |
| CICIoMT2024 | Diffusion-style | -43.54 | [-51.16, -35.91] |
| CICIoMT2024 | GAN-style | -44.05 | [-68.96, -19.15] |
| Clearscope | Candidate | +0.21 | [-0.14, +0.55] |
| Clearscope | Diffusion-style | -0.36 | [-1.43, +0.71] |
| Clearscope | GAN-style | +0.31 | [-0.34, +0.96] |
| Covertype | Candidate | +35.08 | [+27.91, +42.24] |
| Covertype | Diffusion-style | +19.49 | [-7.57, +46.55] |
| Covertype | GAN-style | -1.38 | [-33.10, +30.33] |
| KDD-probe | Candidate | +2.51 | [+1.82, +3.20] |
| KDD-probe | Diffusion-style | +24.05 | [+14.35, +33.76] |
| KDD-probe | GAN-style | +20.62 | [+17.17, +24.06] |
| KDD-U2R | Candidate | +4.77 | [+3.30, +6.24] |
| KDD-U2R | Diffusion-style | +12.46 | [-0.86, +25.79] |
| KDD-U2R | GAN-style | +29.74 | [+19.86, +39.63] |
| Monkeypox | Candidate | +28.21 | [+25.24, +31.17] |
| Monkeypox | Diffusion-style | +7.64 | [+6.19, +9.09] |
| Monkeypox | GAN-style | -0.05 | [-0.19, +0.09] |
| Reuters-corn | Candidate | +0.46 | [+0.20, +0.73] |
| Reuters-corn | Diffusion-style | -2.36 | [-3.77, -0.95] |
| Reuters-corn | GAN-style | -4.87 | [-7.63, -2.11] |
| StreamSpot | Candidate | +0.00 | [+0.00, +0.00] |
| StreamSpot | Diffusion-style | +4.10 | [+1.99, +6.21] |
| StreamSpot | GAN-style | +3.44 | [+2.21, +4.66] |

Intervals lie entirely above zero in 16/33 settings, entirely below zero in 6/33, and include zero in 11.

### Both updates over both-frozen control

Full minus both-frozen inspection recall. Similarity feedback remains enabled in both conditions.

| Dataset | Generator | Paired difference | 95% interval |
|---|---|---:|---:|
| AID362 | Candidate | -20.87 | [-25.33, -16.41] |
| AID362 | Diffusion-style | +1.44 | [-2.55, +5.42] |
| AID362 | GAN-style | +0.10 | [-0.18, +0.39] |
| aPascal | Candidate | +10.51 | [+7.04, +13.99] |
| aPascal | Diffusion-style | +44.72 | [+12.11, +77.32] |
| aPascal | GAN-style | +55.33 | [+47.22, +63.44] |
| CelebA-bald | Candidate | -31.08 | [-32.97, -29.19] |
| CelebA-bald | Diffusion-style | -3.03 | [-4.76, -1.29] |
| CelebA-bald | GAN-style | +1.54 | [-0.19, +3.27] |
| CICIoMT2024 | Candidate | -1.33 | [-2.06, -0.61] |
| CICIoMT2024 | Diffusion-style | +52.97 | [+50.15, +55.80] |
| CICIoMT2024 | GAN-style | +56.87 | [+52.13, +61.61] |
| Clearscope | Candidate | +1.18 | [+0.41, +1.95] |
| Clearscope | Diffusion-style | +11.33 | [+6.65, +16.02] |
| Clearscope | GAN-style | +11.64 | [+9.61, +13.67] |
| Covertype | Candidate | -34.87 | [-42.04, -27.70] |
| Covertype | Diffusion-style | -10.10 | [-29.47, +9.27] |
| Covertype | GAN-style | +15.38 | [-5.81, +36.58] |
| KDD-probe | Candidate | -2.51 | [-3.20, -1.82] |
| KDD-probe | Diffusion-style | -23.64 | [-33.61, -13.67] |
| KDD-probe | GAN-style | -20.62 | [-24.06, -17.17] |
| KDD-U2R | Candidate | -4.77 | [-6.24, -3.30] |
| KDD-U2R | Diffusion-style | -9.38 | [-19.92, +1.15] |
| KDD-U2R | GAN-style | -29.74 | [-39.63, -19.86] |
| Monkeypox | Candidate | -28.67 | [-32.02, -25.31] |
| Monkeypox | Diffusion-style | -8.00 | [-9.13, -6.87] |
| Monkeypox | GAN-style | +0.05 | [-0.09, +0.19] |
| Reuters-corn | Candidate | -0.46 | [-0.73, -0.20] |
| Reuters-corn | Diffusion-style | +7.69 | [+4.90, +10.49] |
| Reuters-corn | GAN-style | +14.31 | [+9.96, +18.66] |
| StreamSpot | Candidate | +0.00 | [+0.00, +0.00] |
| StreamSpot | Diffusion-style | -4.10 | [-6.21, -1.99] |
| StreamSpot | GAN-style | -3.44 | [-4.66, -2.21] |

Intervals lie entirely above zero in 10/33 settings, entirely below zero in 15/33, and include zero in 8.

### Generator and weight-learning interaction

Full minus frozen-generator minus frozen-weights plus both-frozen inspection recall. This difference of differences tests whether the effect of one update depends on the other.

| Dataset | Generator | Paired difference | 95% interval |
|---|---|---:|---:|
| AID362 | Candidate | -5.03 | [-9.69, -0.36] |
| AID362 | Diffusion-style | +1.13 | [-2.00, +4.26] |
| AID362 | GAN-style | +0.05 | [-0.09, +0.19] |
| aPascal | Candidate | +22.10 | [+19.37, +24.84] |
| aPascal | Diffusion-style | +40.21 | [+7.97, +72.44] |
| aPascal | GAN-style | +51.59 | [+41.59, +61.59] |
| CelebA-bald | Candidate | +3.90 | [+1.71, +6.08] |
| CelebA-bald | Diffusion-style | -2.72 | [-4.00, -1.43] |
| CelebA-bald | GAN-style | +0.92 | [-0.10, +1.94] |
| CICIoMT2024 | Candidate | +30.41 | [+27.51, +33.31] |
| CICIoMT2024 | Diffusion-style | +37.23 | [+27.96, +46.51] |
| CICIoMT2024 | GAN-style | +30.31 | [+8.75, +51.87] |
| Clearscope | Candidate | +1.08 | [+0.42, +1.73] |
| Clearscope | Diffusion-style | -6.97 | [-10.61, -3.33] |
| Clearscope | GAN-style | -5.38 | [-7.67, -3.10] |
| Covertype | Candidate | +27.85 | [+21.05, +34.64] |
| Covertype | Diffusion-style | +3.85 | [-16.82, +24.51] |
| Covertype | GAN-style | +15.69 | [-1.58, +32.96] |
| KDD-probe | Candidate | +14.62 | [+12.09, +17.14] |
| KDD-probe | Diffusion-style | +28.87 | [+20.12, +37.62] |
| KDD-probe | GAN-style | +33.95 | [+28.79, +39.11] |
| KDD-U2R | Candidate | +19.69 | [+17.60, +21.78] |
| KDD-U2R | Diffusion-style | +25.08 | [+11.48, +38.67] |
| KDD-U2R | GAN-style | +23.95 | [+12.46, +35.43] |
| Monkeypox | Candidate | +0.46 | [-0.36, +1.29] |
| Monkeypox | Diffusion-style | +0.36 | [-0.17, +0.89] |
| Monkeypox | GAN-style | -0.05 | [-0.19, +0.09] |
| Reuters-corn | Candidate | +0.46 | [-0.01, +0.93] |
| Reuters-corn | Diffusion-style | -5.23 | [-6.67, -3.80] |
| Reuters-corn | GAN-style | -4.97 | [-15.68, +5.73] |
| StreamSpot | Candidate | +0.00 | [+0.00, +0.00] |
| StreamSpot | Diffusion-style | +6.05 | [+3.65, +8.45] |
| StreamSpot | GAN-style | +2.72 | [+1.18, +4.25] |

Intervals lie entirely above zero in 17/33 settings, entirely below zero in 5/33, and include zero in 11.

## Main findings

- Enabling weight learning while generator adaptation remains active: the paired interval is above zero in 21/33 settings, below zero in 0/33, and includes zero in 12.
- Enabling generator adaptation against fixed weights: the paired interval is above zero in 19/33 settings, below zero in 7/33, and includes zero in 7.
- Enabling both updates over the both-frozen control: the paired interval is above zero in 10/33 settings, below zero in 15/33, and includes zero in 8.

These controls support conditional benefits from defender weight learning. Generator adaptation can increase or decrease evasion, and the complete interaction does not improve defender recall in every dataset/generator setting.

## Interpretation and limits

Effects vary by dataset, generator, and which other mechanism is active. Inspect both weight-learning contrasts and both generator-adaptation contrasts in `paired_effects.csv`; `generator_weight_interaction` reports their factorial interaction. Positive defender recall and positive attacker escape have opposite interpretations.

Generator evasion should be interpreted alongside the unrealism-proxy contrasts, which are also supplied. A rise in escape rate alone does not establish improved semantic attack validity. `condition_summary.csv` also reports how often mixed feedback permitted weight updates and how often neural parameters changed; the candidate sampler has no neural parameters.

Post-feedback rankings use labels from the same round's initial inspection. They measure feedback-assisted prioritization, while original inspection metrics count what was actually inspected. The no-similarity contrast is a total closed-loop intervention; it does not isolate the immediate score bonus alone.

Five seeds provide a small exploratory sample. Intervals assume independent seed-level replications and an approximately normal mean difference; no multiple-comparison adjustment is applied. The same fixed datasets are reused across seeds, and these experiments evaluate generated positives. They establish mechanism behavior in this simulation, not held-out real-attack generalization or end-to-end detector retraining.

## Files and reproduction

- `run_summary.csv`: each seed's all-round and last-ten-round means.
- `condition_summary.csv`: condition means and seed-level intervals.
- `paired_seed_differences.csv`: the actual matched differences used for inference.
- `paired_effects.csv`: all seven contrasts, both windows, and both evaluation stages.
- `validation.json`: configuration, payload, randomness, and frozen-state checks.
- `paired_effects.png` and trajectory PNGs: effect intervals and seed-mean learning curves.

```bash
python -m unittest discover -s tests -v
python experiments/run_adaptation_controls.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python analysis/analyze_adaptation_controls.py
```

Existing historical and corrected-evaluation outputs are preserved. The study uses separately seeded random streams and single-worker IF execution; its matched contrasts compare fresh runs within this study. Full numerical inputs, settings, software versions, and hashes accompany the results.
