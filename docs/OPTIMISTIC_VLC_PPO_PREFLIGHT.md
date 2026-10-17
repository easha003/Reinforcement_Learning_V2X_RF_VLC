# Optimistic causal VLC PPO preparation

Matched conditional-risk diagnostics, not held-out or hardware certification. The causal estimator was fitted only on training traces. Its selected features are policy-independent, allowing matched per-frame counterfactual comparisons; this does not substitute for sequential PPO validation.

Both architectures use finite TX/RX packet service. The roof model costs nine normalized activation units per requested bundle, versus one for the primary. All missing optical service counts as failure; RF copies remain available.

| Profile | Policy | Density | Mean miss | Cost/packet | RF attempts/packet | Optical service denied / requested |
|---|---|---:|---:|---:|---:|---:|
| primary-serial-v1 | fixed-dup4 | 10 | 8.577271e-04 | 5.0000 | 4.0000 | 0 / 7938 |
| primary-serial-v1 | causal-offload | 10 | 4.559291e-03 | 3.9912 | 2.9912 | 0 / 7938 |
| primary-serial-v1 | oracle-offload | 10 | 1.376494e-04 | 3.1431 | 2.1431 | 0 / 7938 |
| primary-serial-v1 | fixed-dup4 | 20 | 7.473536e-03 | 5.0000 | 4.0000 | 0 / 23204 |
| primary-serial-v1 | causal-offload | 20 | 2.277876e-03 | 2.7916 | 1.7916 | 0 / 23204 |
| primary-serial-v1 | oracle-offload | 20 | 3.252371e-04 | 2.1907 | 1.1907 | 0 / 23204 |
| primary-serial-v1 | fixed-dup4 | 30 | 1.326707e-02 | 5.0000 | 4.0000 | 0 / 38484 |
| primary-serial-v1 | causal-offload | 30 | 1.519140e-03 | 2.2051 | 1.2051 | 0 / 38484 |
| primary-serial-v1 | oracle-offload | 30 | 2.102626e-04 | 1.8059 | 0.8059 | 0 / 38484 |
| roof-eight-serial-v1 | fixed-dup4 | 10 | 7.915540e-04 | 13.0000 | 4.0000 | 136 / 7938 |
| roof-eight-serial-v1 | causal-offload | 10 | 2.505538e-02 | 11.7246 | 2.7246 | 136 / 7938 |
| roof-eight-serial-v1 | oracle-offload | 10 | 1.280599e-02 | 10.8912 | 1.8912 | 136 / 7938 |
| roof-eight-serial-v1 | fixed-dup4 | 20 | 6.205442e-03 | 13.0000 | 4.0000 | 289 / 23204 |
| roof-eight-serial-v1 | causal-offload | 20 | 1.475660e-02 | 10.5828 | 1.5828 | 289 / 23204 |
| roof-eight-serial-v1 | oracle-offload | 20 | 6.608463e-03 | 9.9905 | 0.9905 | 289 / 23204 |
| roof-eight-serial-v1 | fixed-dup4 | 30 | 1.154597e-02 | 13.0000 | 4.0000 | 577 / 38484 |
| roof-eight-serial-v1 | causal-offload | 30 | 1.485521e-02 | 10.0359 | 1.0359 | 577 / 38484 |
| roof-eight-serial-v1 | oracle-offload | 30 | 1.028594e-02 | 9.6666 | 0.6666 | 577 / 38484 |

Final exploratory training budget: `0.05`. Selected by the predeclared 25% margin rule, not an exact-reliability claim.

Training configuration SHA-256: `1d4cf947ac9eade2a24f643b43c4a87a6e5ed5f088f4d386a00efd1a07070a99`.

The scientific evaluation target remains `1e-4`. The building-blocked density-20 propagation floor is not removed by this implementation. A complete preflight authorizes only the smoke run; full training requires a successful smoke and verified checkpoint restore.
