# AV0–AV8 verification record

Branch: `auxiliary-vlc-offload`. Implementation commit: `b8508b5`.
Numerical artifact hashes are recorded in the
[results report](AUXILIARY_VLC_OFFLOAD_RESULTS.md).

## Executed checks

The focused regression command completed with **112 passed** and no skips:

```sh
PYTHONPATH=src ../.venv/bin/python -m pytest -q \
  tests/unit/test_auxiliary_vlc.py \
  tests/unit/test_auxiliary_vlc_results.py \
  tests/unit/test_local_rf_pipeline.py \
  tests/unit/test_joint_risk_oracle.py \
  tests/unit/test_geometry_leakage.py \
  tests/unit/test_vlc_channel_model.py \
  tests/unit/test_vlc_optical_gain.py \
  tests/unit/test_vlc_diversity_physics.py \
  tests/unit/test_endpoint_rf_schedule.py
```

The nine new physics/scheduling tests check selection without invented branch
independence, roof/vehicle/building/self blockage, optical distance and FOV,
half-duplex across carriers, unserved-attempt accounting, spatial reuse, valid
clique bounds, and zero RF demand for optical-only traffic.

The five additional artifact regression tests check source/declaration hashes,
the complete configuration grid, reservation and action-count conservation,
baseline reconciliation, the building-blocked propagation floor, and correct
selection/reporting of the best evaluated configuration. They skip when the
optional local campaign artifacts are absent, such as in a clean clone. These
checks are consistency tests, not independent reliability validation.

Ruff passed for the four added source modules, three study/report/plot scripts,
and two added test modules. Strict mypy passed for the four source modules and
the run/report scripts (six files). `git diff --check` passed.

## Evidence and isolation checks

- Capture and evaluation both completed successfully. All nine validation
  windows and 144 frames were included: 48 frames per density, containing
  7,938 / 23,204 / 38,484 pair-frame observations for densities 10 / 20 / 30.
- Every constructed RF reservation is independently checked by the evaluator
  against conflicts, shared endpoints, slot/carrier bounds, and request counts.
- The full numerical outputs remain local in the ignored
  `artifacts/evaluations/auxiliary_vlc/` directory. The report, configuration,
  implementation, and tests are version controlled.
- Report and plot generation completed. The geometry and offload/scheduling
  figures were visually reviewed; the plotted probability floor is labeled.
- The diff from base `1041b11` adds only the isolated AV modules and evaluation
  configuration under `src/` and `configs/`. Existing production code, PPO
  training profiles, and traces were not edited. The added modules are not
  imported by the production rollout/training code.
- No PPO training or test-split evaluation was launched. Hardware calibration,
  optical multi-packet service/interference, and deployable coordination remain
  outside the evidence established by this study.
