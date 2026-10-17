# Reliability Recovery RR2 Propagation Screen

## Result

RR2 passes its necessary-condition gate for every declared auxiliary level
except the unchanged optical control. The weakest survivor is the analytical
90% rescue case (`q=0.1`). No trace was reopened: because the frozen VD4
control already stores every fixed-action mean, multiplying the independent
auxiliary residual `q` into VLC-containing actions is an exact linear
conditional-risk transformation.

Artifact:
`artifacts/evaluations/reliability_recovery_propagation_frontier.json`, SHA-256
`dad3cf7b325a2340dd25902768db8062e1698a3a78fdc23a3211f0ab43c9394b`.

| Auxiliary rescue | Residual `q` | d10 lower bound | d20 lower bound | d30 lower bound | All-density gate |
|---:|---:|---:|---:|---:|---|
| 0% (control) | 1 | `5.2415e-61` | `1.182919e-4` | `1.7950e-61` | fail |
| 90% | 0.1 | `5.2415e-62` | `1.182919e-5` | `1.7950e-62` | pass |
| 99% | 0.01 | `5.2415e-63` | `1.182919e-6` | `1.7950e-63` | pass |
| 99.9% | 0.001 | `5.2415e-64` | `1.182919e-7` | `1.7950e-64` | pass |
| 99.99% | 0.0001 | `5.2415e-65` | `1.182919e-8` | `1.7950e-65` | pass |
| 100% bound | 0 | 0 | 0 | 0 | pass |

For every nonzero improved level, the propagation oracle chooses `DUP-4` on
all rows: multiplying the optical miss by `q<1` breaks the former `RF-4` versus
`DUP-4` tie on optical-unavailable rows. At the zero-risk mathematical bound,
usable rows select the cheaper `VLC` action while fallback rows remain
contractually forced to `DUP-4`.

## Interpretation

The result proves that the propagation tail can be moved below `1e-4` if a new
path genuinely rescues at least 90% of primary-path misses under the declared
independence bound. It does not show that the current receiver hardware does
this; VD4 already showed it does not.

RR3 is now authorized for the five propagation survivors. It must determine
whether 90% rescue is still sufficient once population actions create local RF
collision and receiver half-duplex exposure, and how the answer changes under
the three optimistic RF coordination bounds.
