## Table 1: modulated MoE K=256 vs coordinate MLPs, 100 epochs

Mean ± sample standard deviation over seeds 42, 43, 44; 100 epochs, Adam 1e-3, batch 512, L1 loss; best validation checkpoint. Better / worse: difference of seed means larger than 2 SE.

### Test MAE (×10⁻³)

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 1.94 ± 0.12 | 2.91 ± 0.22 | 2.86 ± 0.27 | better | better |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.49 ± 0.04 | 2.39 ± 0.21 | 1.76 ± 0.10 | better | better |
| Thingi10K | Balloons | 0 | 0.38 ± 0.04 | 1.75 ± 0.16 | 1.62 ± 0.19 | better | better |
| Thingi10K | Necklace rack | 2 | 3.21 ± 0.28 | 4.69 ± 0.24 | 3.80 ± 0.09 | better | better |
| Thingi10K | Cuckoo clock | 2 | 3.14 ± 0.03 | 4.62 ± 0.28 | 3.24 ± 0.07 | better | better |
| Thingi10K | Lightsaber part | 5 | 4.91 ± 0.22 | 6.56 ± 1.03 | 4.01 ± 0.07 | better | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 2.92 ± 0.10 | 2.84 ± 0.30 | 2.41 ± 0.09 | tie | worse |
| Thingi10K | PCB vise | 17 | 2.55 ± 0.10 | 2.60 ± 0.09 | 2.23 ± 0.18 | tie | worse |
| Thingi10K | Catalan wireframe polyhedron | 29 | 4.65 ± 0.23 | 8.72 ± 0.43 | 4.79 ± 0.45 | better | tie |
| Thingi10K | Snowflake ornament | 60 | 2.43 ± 0.04 | 3.50 ± 0.09 | 2.71 ± 0.12 | better | better |
| Thingi10K | Star flake | 61 | 2.30 ± 0.07 | 3.35 ± 0.41 | 2.66 ± 0.08 | better | better |
| ShapeNet | ShapeNet airplane |  | 4.42 ± 0.12 | 5.58 ± 0.39 | 3.94 ± 0.09 | better | worse |
| ShapeNet | ShapeNet lamp |  | 4.82 ± 0.19 | 7.15 ± 0.71 | 4.61 ± 0.35 | better | tie |

All 13 shapes, vs matched MLP: 11 better / 2 tie / 0 worse, mean relative difference -33.9%; vs MLP 256: 7 better / 2 tie / 4 worse, mean relative difference -11.7%.

### Near-surface MAE (×10⁻³)

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 1.83 ± 0.15 | 3.58 ± 0.45 | 2.52 ± 0.32 | better | better |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.25 ± 0.02 | 1.63 ± 0.14 | 1.17 ± 0.07 | better | better |
| Thingi10K | Balloons | 0 | 0.28 ± 0.03 | 1.27 ± 0.14 | 1.12 ± 0.11 | better | better |
| Thingi10K | Necklace rack | 2 | 3.58 ± 0.33 | 5.02 ± 0.37 | 3.70 ± 0.30 | better | tie |
| Thingi10K | Cuckoo clock | 2 | 3.58 ± 0.07 | 4.48 ± 0.31 | 3.08 ± 0.16 | better | worse |
| Thingi10K | Lightsaber part | 5 | 6.02 ± 0.37 | 7.42 ± 1.06 | 4.48 ± 0.14 | better | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 3.48 ± 0.14 | 3.17 ± 0.45 | 2.22 ± 0.11 | tie | worse |
| Thingi10K | PCB vise | 17 | 3.10 ± 0.10 | 2.97 ± 0.17 | 2.55 ± 0.30 | tie | worse |
| Thingi10K | Catalan wireframe polyhedron | 29 | 4.71 ± 0.21 | 7.02 ± 0.21 | 4.64 ± 0.55 | better | tie |
| Thingi10K | Snowflake ornament | 60 | 2.83 ± 0.04 | 3.27 ± 0.04 | 2.82 ± 0.02 | better | tie |
| Thingi10K | Star flake | 61 | 2.68 ± 0.02 | 2.75 ± 0.04 | 2.56 ± 0.07 | better | worse |
| ShapeNet | ShapeNet airplane |  | 5.21 ± 0.24 | 6.07 ± 0.47 | 4.07 ± 0.29 | better | worse |
| ShapeNet | ShapeNet lamp |  | 5.46 ± 0.34 | 7.35 ± 0.81 | 4.47 ± 0.40 | better | worse |

All 13 shapes, vs matched MLP: 11 better / 2 tie / 0 worse, mean relative difference -27.2%; vs MLP 256: 3 better / 3 tie / 7 worse, mean relative difference +0.2%.

### Chamfer / floor

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 1.255 ± 0.027 | 2.210 ± 0.366 | 1.670 ± 0.181 | better | better |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.998 ± 0.000 | 1.039 ± 0.011 | 1.015 ± 0.007 | better | better |
| Thingi10K | Balloons | 0 | 1.009 ± 0.000 | 1.049 ± 0.008 | 1.037 ± 0.007 | better | better |
| Thingi10K | Necklace rack | 2 | 1.425 ± 0.080 | 3.629 ± 0.248 | 2.914 ± 0.147 | better | better |
| Thingi10K | Cuckoo clock | 2 | 1.422 ± 0.019 | 1.810 ± 0.237 | 1.371 ± 0.012 | better | worse |
| Thingi10K | Lightsaber part | 5 | 1.521 ± 0.054 | 1.983 ± 0.377 | 1.317 ± 0.012 | better | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 1.590 ± 0.120 | 1.331 ± 0.061 | 1.217 ± 0.007 | worse | worse |
| Thingi10K | PCB vise | 17 | 1.370 ± 0.011 | 1.320 ± 0.035 | 1.270 ± 0.048 | worse | worse |
| Thingi10K | Catalan wireframe polyhedron | 29 | 1.203 ± 0.016 | 1.580 ± 0.093 | 1.204 ± 0.067 | better | tie |
| Thingi10K | Snowflake ornament | 60 | 1.417 ± 0.021 | 1.899 ± 0.067 | 1.749 ± 0.018 | better | better |
| Thingi10K | Star flake | 61 | 1.473 ± 0.035 | 1.823 ± 0.129 | 1.594 ± 0.010 | better | better |
| ShapeNet | ShapeNet airplane |  | 2.187 ± 0.059 | 2.480 ± 0.186 | 1.833 ± 0.123 | better | worse |
| ShapeNet | ShapeNet lamp |  | 2.688 ± 0.279 | 3.737 ± 0.849 | 1.852 ± 0.079 | better | worse |

All 13 shapes, vs matched MLP: 11 better / 0 tie / 2 worse, mean relative difference -18.6%; vs MLP 256: 6 better / 1 tie / 6 worse, mean relative difference +1.2%.

### Volume IoU

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 0.927 ± 0.008 | 0.821 ± 0.059 | 0.883 ± 0.027 | better | better |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.999 ± 0.000 | 0.993 ± 0.001 | 0.996 ± 0.000 | better | better |
| Thingi10K | Balloons | 0 | 0.998 ± 0.000 | 0.994 ± 0.001 | 0.995 ± 0.001 | better | better |
| Thingi10K | Necklace rack | 2 | 0.881 ± 0.011 | 0.701 ± 0.060 | 0.754 ± 0.011 | better | better |
| Thingi10K | Cuckoo clock | 2 | 0.946 ± 0.004 | 0.928 ± 0.007 | 0.949 ± 0.003 | better | tie |
| Thingi10K | Lightsaber part | 5 | 0.882 ± 0.007 | 0.811 ± 0.055 | 0.910 ± 0.002 | better | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 0.524 ± 0.022 | 0.566 ± 0.034 | 0.628 ± 0.015 | tie | worse |
| Thingi10K | PCB vise | 17 | 0.806 ± 0.019 | 0.786 ± 0.021 | 0.803 ± 0.023 | tie | tie |
| Thingi10K | Catalan wireframe polyhedron | 29 | 0.842 ± 0.007 | 0.721 ± 0.025 | 0.845 ± 0.022 | better | tie |
| Thingi10K | Snowflake ornament | 60 | 0.655 ± 0.018 | 0.554 ± 0.029 | 0.607 ± 0.028 | better | better |
| Thingi10K | Star flake | 61 | 0.599 ± 0.028 | 0.547 ± 0.032 | 0.564 ± 0.002 | better | better |
| ShapeNet | ShapeNet airplane |  | 0.788 ± 0.006 | 0.758 ± 0.015 | 0.820 ± 0.012 | better | worse |
| ShapeNet | ShapeNet lamp |  | 0.655 ± 0.017 | 0.530 ± 0.083 | 0.738 ± 0.030 | better | worse |

All 13 shapes, vs matched MLP: 11 better / 2 tie / 0 worse, mean relative difference +9.0%; vs MLP 256: 6 better / 3 tie / 4 worse, mean relative difference +0.1%.
