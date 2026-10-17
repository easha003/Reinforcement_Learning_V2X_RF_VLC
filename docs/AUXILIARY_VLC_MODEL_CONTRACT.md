# AV optical and scheduling contract

This is a validation-only model study, not a calibrated hardware deployment.
The historical primary result is retained as a matched control. New profiles
use the same frozen scene and existing regulatory-derived intensity artifact.

## Auxiliary optics

The declared grid contains two bumper sectors at ±45 degrees, four bumper
sectors, four roof sectors, and eight roof sectors. Yaw angles are relative to
vehicle heading. Bumper emitters and receivers lie 1 cm beyond the rectangular
body surface; heights are 0.70 m and 0.55 m respectively. Roof modules are at
body centre, 5 cm above the vehicle's own roof. These are engineering placement
assumptions, not measurements. Roof height consequently varies by vehicle type.

Every candidate includes four receivers facing 0/90/180/270 degrees, each with
the inherited 60-degree acceptance semi-angle, area, concentrator, noise model,
and coding. Wider angular coverage therefore incurs additional receiver hardware;
it does not give one detector an impossible combination of wide FOV and high gain.
Full slant distance and 3D receiver incidence are used for new rays. Signed yaw
and elevation sample the unchanged non-Lambertian intensity pattern.

Every ray is checked against existing building footprints, vehicle bodies, and
its own endpoint bodies. Buildings are opaque at vehicle mounting heights.
Roof placement can pass above a passenger car but does not automatically pass
above a truck. No blockage probability is resampled between primary and auxiliary
links. The primary historical model checks vehicle blockage but omits buildings;
the study also reports a building-aware primary control and applies that stricter
primary path when evaluating new auxiliary profiles.

The primary coded block occupies 0–2.4 ms and the auxiliary block 2.4–4.8 ms.
All installed auxiliary sectors send the same packet in that second phase.
The result uses the best individual branch's conditional miss probability,
without multiplying branches or crediting independent decoding. Each auxiliary
emitter incurs one additional normalized activation unit per optical packet.
This count is not a measured electrical-energy or monetary cost. Multi-packet
optical endpoint demand and unmodeled interference remain claim limitations.

The perfect-aiming/decoding roof result is a separate geometry bound. It sets
auxiliary miss to zero only when the roof-to-roof ray is clear of the same scene.
It is not a realizable candidate and cannot authorize training.

The reused pattern is explicitly marked MODELLED in its manifest. It spans
±25 degrees horizontally and −12/+4 degrees vertically; parts outside the
regulatory test region are model extrapolations. Rotating it produces a bounded
architecture sensitivity, not a newly calibrated side-facing or roof lamp.
No unpublished auxiliary lamp measurements are assumed.

## RF/offload/scheduling

Selective VLC admission is evaluated at `1e-5`, `1e-4`, and `1e-3` optical miss.
The `1e-3` threshold is exploratory and does not satisfy an individual `1e-4`
packet guarantee. Every case reports aggregate risk separately for each density.
Unusable actor rows retain DUP-4. Current-truth admission is an oracle bound;
a causal observation model for auxiliary availability is future work.

The unscheduled comparison uses the existing local RF assembler unchanged.
The explicit centralized scheduler instead reserves five 2-ms slots within the
10-ms deadline on four complete carrier resources. It uses the inherited 200-m
transmitter conflict graph, and a single radio at every physical endpoint.
Spatial neighbors cannot use the same carrier in the same slot; a shared
endpoint cannot participate in two flows in one slot even on different carriers.
Every reservation is independently validated. Unserved attempts remain missing
in the packet's decoding exponent; a flow with no RF service retains optical
miss (or miss one if it has no optical copy).

Three deterministic allocation orders are compared. A greedy failure alone is
inconclusive. The study separately reports valid endpoint-demand and explicitly
verified clique-demand lower bounds. The latter certify failure of the requested
reservation set, not necessarily failure of every lower-retry communication policy.

Scheduling assumes perfect centralized knowledge, synchronization, no guard or
signaling overhead, no outside traffic, and the declared interference graph.
It is an explicit scheduling upper bound, not a full MAC protocol. A successful
schedule avoids the conflicts it explicitly checks; it does not demonstrate
absence of real-world hidden interference or synchronization errors.

## Literature motivation and evidence limits

Angular receiver banks and select-best reception are supported as architecture
choices by Lopez Barrios and Morales-Cespedes, *On the Design of Wide FoV Angle
Diversity Receivers for Vehicle-to-Vehicle VLC*, IEEE VTC Spring 2024,
https://ieeevtc.org/vtc2024spring/DATA/PID2024002171.pdf (system model, pp. 1–2).
That paper does not calibrate this study's auxiliary roof/side transmitters or
establish its deadline-miss target. The existing pattern's provenance remains
the source manifest and its regulatory-envelope construction.
