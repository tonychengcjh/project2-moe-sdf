## Table 1b: modulated MoE K=256 vs coordinate MLPs, 300 epochs

Same protocol with 300 epochs (Thingi10K only).

### Test MAE (×10⁻³)

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 1.18 ± 0.10 | 1.76 ± 0.22 | 1.45 ± 0.11 | better | better |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.29 ± 0.02 | 1.53 ± 0.13 | 1.32 ± 0.10 | better | better |
| Thingi10K | Balloons | 0 | 0.22 ± 0.03 | 1.23 ± 0.14 | 1.14 ± 0.07 | better | better |
| Thingi10K | Necklace rack | 2 | 2.15 ± 0.15 | 3.17 ± 0.38 | 2.51 ± 0.22 | better | better |
| Thingi10K | Cuckoo clock | 2 | 2.01 ± 0.17 | 3.11 ± 0.36 | 2.08 ± 0.10 | better | tie |
| Thingi10K | Lightsaber part | 5 | 3.41 ± 0.06 | 4.05 ± 0.44 | 2.56 ± 0.11 | better | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 1.97 ± 0.02 | 1.97 ± 0.12 | 1.56 ± 0.04 | tie | worse |
| Thingi10K | PCB vise | 17 | 1.71 ± 0.06 | 1.72 ± 0.05 | 1.53 ± 0.14 | tie | worse |
| Thingi10K | Catalan wireframe polyhedron | 29 | 3.80 ± 0.10 | 5.62 ± 0.43 | 3.05 ± 0.39 | better | worse |
| Thingi10K | Snowflake ornament | 60 | 1.95 ± 0.01 | 2.40 ± 0.03 | 2.14 ± 0.04 | better | better |
| Thingi10K | Star flake | 61 | 1.84 ± 0.10 | 2.33 ± 0.13 | 2.00 ± 0.04 | better | better |

All 11 shapes, vs matched MLP: 9 better / 2 tie / 0 worse, mean relative difference -32.0%; vs MLP 256: 6 better / 1 tie / 4 worse, mean relative difference -10.6%.

### Near-surface MAE (×10⁻³)

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 0.99 ± 0.17 | 2.07 ± 0.45 | 1.13 ± 0.15 | better | tie |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.16 ± 0.02 | 1.09 ± 0.06 | 0.83 ± 0.06 | better | better |
| Thingi10K | Balloons | 0 | 0.17 ± 0.02 | 0.93 ± 0.12 | 0.78 ± 0.10 | better | better |
| Thingi10K | Necklace rack | 2 | 2.35 ± 0.15 | 3.31 ± 0.44 | 2.34 ± 0.30 | better | tie |
| Thingi10K | Cuckoo clock | 2 | 2.17 ± 0.22 | 2.97 ± 0.33 | 1.89 ± 0.15 | better | tie |
| Thingi10K | Lightsaber part | 5 | 4.22 ± 0.08 | 4.71 ± 0.45 | 2.87 ± 0.09 | tie | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 2.41 ± 0.03 | 2.08 ± 0.16 | 1.52 ± 0.05 | worse | worse |
| Thingi10K | PCB vise | 17 | 2.11 ± 0.07 | 2.03 ± 0.18 | 1.64 ± 0.23 | tie | worse |
| Thingi10K | Catalan wireframe polyhedron | 29 | 3.96 ± 0.10 | 5.20 ± 0.22 | 3.04 ± 0.36 | better | worse |
| Thingi10K | Snowflake ornament | 60 | 2.51 ± 0.05 | 2.68 ± 0.10 | 2.42 ± 0.00 | better | worse |
| Thingi10K | Star flake | 61 | 2.32 ± 0.09 | 2.47 ± 0.10 | 2.23 ± 0.08 | tie | tie |

All 11 shapes, vs matched MLP: 7 better / 3 tie / 1 worse, mean relative difference -27.4%; vs MLP 256: 2 better / 4 tie / 5 worse, mean relative difference +1.5%.

### Chamfer / floor

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 1.090 ± 0.028 | 1.505 ± 0.159 | 1.107 ± 0.024 | better | tie |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.997 ± 0.002 | 1.013 ± 0.004 | 1.008 ± 0.002 | better | better |
| Thingi10K | Balloons | 0 | 1.007 ± 0.002 | 1.027 ± 0.006 | 1.017 ± 0.003 | better | better |
| Thingi10K | Necklace rack | 2 | 1.234 ± 0.031 | 2.650 ± 0.433 | 1.736 ± 0.443 | better | tie |
| Thingi10K | Cuckoo clock | 2 | 1.201 ± 0.027 | 1.398 ± 0.032 | 1.176 ± 0.021 | better | tie |
| Thingi10K | Lightsaber part | 5 | 1.300 ± 0.015 | 1.380 ± 0.086 | 1.198 ± 0.015 | tie | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 1.296 ± 0.033 | 1.206 ± 0.016 | 1.159 ± 0.005 | worse | worse |
| Thingi10K | PCB vise | 17 | 1.233 ± 0.011 | 1.204 ± 0.022 | 1.157 ± 0.015 | worse | worse |
| Thingi10K | Catalan wireframe polyhedron | 29 | 1.141 ± 0.008 | 1.250 ± 0.035 | 1.086 ± 0.021 | better | worse |
| Thingi10K | Snowflake ornament | 60 | 1.342 ± 0.008 | 1.753 ± 0.009 | 1.594 ± 0.075 | better | better |
| Thingi10K | Star flake | 61 | 1.388 ± 0.019 | 1.589 ± 0.006 | 1.444 ± 0.042 | better | better |

All 11 shapes, vs matched MLP: 8 better / 1 tie / 2 worse, mean relative difference -12.7%; vs MLP 256: 4 better / 3 tie / 4 worse, mean relative difference -1.6%.

### Volume IoU

| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |
|---|---|---:|---:|---:|---:|---|---|
| Thingi10K | Three blocks (100028) |  | 0.957 ± 0.009 | 0.903 ± 0.030 | 0.929 ± 0.009 | better | better |
| Thingi10K | Spherical-harmonic sphere | 0 | 0.999 ± 0.000 | 0.996 ± 0.000 | 0.997 ± 0.000 | better | better |
| Thingi10K | Balloons | 0 | 0.999 ± 0.000 | 0.995 ± 0.001 | 0.996 ± 0.000 | better | better |
| Thingi10K | Necklace rack | 2 | 0.907 ± 0.012 | 0.785 ± 0.047 | 0.863 ± 0.034 | better | better |
| Thingi10K | Cuckoo clock | 2 | 0.961 ± 0.004 | 0.954 ± 0.001 | 0.968 ± 0.005 | better | worse |
| Thingi10K | Lightsaber part | 5 | 0.919 ± 0.003 | 0.901 ± 0.015 | 0.941 ± 0.004 | tie | worse |
| Thingi10K | Pocket PiGRRL case | 11 | 0.607 ± 0.017 | 0.689 ± 0.077 | 0.792 ± 0.011 | tie | worse |
| Thingi10K | PCB vise | 17 | 0.826 ± 0.010 | 0.830 ± 0.013 | 0.824 ± 0.044 | tie | tie |
| Thingi10K | Catalan wireframe polyhedron | 29 | 0.869 ± 0.003 | 0.826 ± 0.011 | 0.902 ± 0.014 | better | worse |
| Thingi10K | Snowflake ornament | 60 | 0.670 ± 0.020 | 0.594 ± 0.004 | 0.654 ± 0.037 | better | tie |
| Thingi10K | Star flake | 61 | 0.623 ± 0.016 | 0.567 ± 0.012 | 0.616 ± 0.025 | better | tie |

All 11 shapes, vs matched MLP: 8 better / 3 tie / 0 worse, mean relative difference +3.7%; vs MLP 256: 4 better / 3 tie / 4 worse, mean relative difference -1.6%.
