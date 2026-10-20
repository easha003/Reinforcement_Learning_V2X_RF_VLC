# Roof-VLC capacity v2: gated exploration

Status: the older roof PPO seed-1001 run was retired and copied to
`../../vlc-diversity-frontier-worktree/artifacts/archive/optimistic-vlc-ppo-roof-seed1001-20261017/`.
Its original checkpoint and logs remain in place. This branch starts from
`auxiliary-vlc-offload` commit `f4ce027` and does not change the separate
`causal-teacher-ppo` worktree or its primary-VLC P2 findings.

1. **Capacity audit (complete).** Reproduce the frozen all-optical
   validation denials under the original 10-ms/4.8-ms two-slot roof rule.
   Compute the exact maximum number of optical requests that separate finite
   TX/RX endpoint banks can admit. Partition old denials into avoidable greedy
   assignments versus requests that exceed two-slot endpoint capacity.
   This is development-only and makes no packet-reliability claim. The
   [result](ROOF_VLC_CAPACITY_AUDIT_RESULTS.md) found 83, 125, and 206
   greedy-avoidable denials at densities 10, 20, and 30, alongside genuine
   two-slot overload.
2. **Minimal 10-ms intervention (complete).**
   Greedy denials were material, so `roof-eight-capacity-v2` now uses a
   deterministic maximum-cardinality two-slot assignment with the *same*
   hardware/timing. Its all-optical service counts attain the exact endpoint
   capacity bound on every audited validation frame. The original v1 path is
   unchanged. Matched packet outcomes were measured in step 3.
   Preserve original `roof-eight-serial-v1` unchanged; use a versioned v2.
3. **Matched preflight (complete).** The [matched results](ROOF_CAPACITY_V2_PREFLIGHT_RESULTS.md)
   replay the same validation frames and packet tape against archived primary
   and roof v1 references. The roof v2 scheduler improves all three roof-v1
   policies but does not close the causal-controller gap to primary VLC. The
   three validation windows vary considerably, so these are preflight
   estimates, not a held-out statistical verdict. A longer deadline remains
   a separate sensitivity experiment requiring both arms to be rerun.
4. **Fresh PPO gate (not passed for roof v2).** Do not launch full roof v2 PPO:
   the matched causal miss/resource opportunity is not established. The next
   bounded experiment should declare a parallel optical-service profile with
   independent optical chains and the same 10-ms deadline, then repeat the
   preflight before considering a new PPO. Service-aware RF fallback alone
   cannot explain the full v2 gap at densities 10 and 20, even under an
   unrealistically generous one-miss-per-denial bound. If a later profile
   passes, freeze its causal comparator, PPO budget, seeds, and stop rule;
   run smoke and checkpoint restoration, then begin from transition zero in a
   new output directory. The retired checkpoint cannot be resumed under
   changed source/config.

No test split, new full PPO run, or deadline change is authorized merely by
this plan. The independent primary-VLC comparison remains untouched.
