# Student DAgger with teacher-dr-v11

Date: 2026-11-28; updated 2026-11-29

This run continues the student at iteration 10000 with the teacher-dr-v11 actor at iteration 10000. It uses pure DAgger (`rl_depth=False`), not depth-PPO.

## 1. Configuration and checkpoint composition

`Go2StudentCfg` / `Go2StudentCfgPPO` inherit `Go2TeacherDRCfg` / `Go2TeacherDRCfgPPO`, so the student uses the same domain randomization, wall-stage rewards and termination semantics as the teacher. In particular, the remote v11 training configuration explicitly keeps:

```python
enable_wococo_armed_term_exempt = False
```

The student retains its depth pipeline, `min_terrain_level=4`, immediate action-delay latch, and disabled yaw-tracking termination. DAgger action noise remains `0.0`; Roman's original value was `0.15`.

The warm-start checkpoint is stored outside git as:

```text
legged_gym/logs/extreme-parkour/student10000-teacher-dr-v11-10000/model_0.pt
```

Its composition is:

| Component | Source |
|---|---|
| Teacher actor | `teacher-dr-v11/model_10000.pt` |
| Depth actor / depth encoder / estimator | `student/model_10000.pt` |
| Adaptive foothold table | teacher-dr-v11, `updates=13995` |
| Iteration counter | 0 |

The original student checkpoint does not contain `depth_actor_optimizer`, so this is a **weight warm start with fresh Adam state**, not an exact optimizer resume. The old student checkpoint embeds the teacher-3200 actor; loading it alone would therefore continue distilling the old teacher.

A one-iteration smoke test verified that the teacher, estimator and foothold table remained fixed, while 16/26 depth-actor tensors and 18/18 depth-encoder tensors updated.

## 2. Terrain and startup cache

The initial build used the full geometry:

- 10 rows x 80 columns = **800 terrains**.
- Initial environments were drawn from levels 4 and 5, but physical rows 0-3 were still built.
- Geometry checksum: `1978216526`.
- Canonical student cache: `r10xc80_hs0.01_f46daf814289.pkl`.

The current build removes only physical rows 0-3 with `build_row_offset=4`; the logical curriculum remains on the original 0-9 scale (section 6). Its cache is `r10xc80_hs0.01_500614718326.pkl`, with geometry checksum `1162869934`.

Terrain-cache keys include source-code hashes. The geometry checksum must be checked when reusing a cache; equal row/column counts alone are not sufficient. A cache hit only avoids Delatin conversion. PhysX mesh/BVH construction and Warp camera initialization still dominate startup.

## 3. PW-hole sort chunking

`_apply_pw_holes` computes one quantile threshold per environment. It now processes 64 environments at a time instead of sorting the entire 280 x 480 x 270 batch at once.

This is numerically equivalent: sorting is independent along the environment dimension, thresholds are concatenated in the original order, and the low-frequency noise state is advanced exactly once. A 130-environment equivalence test, including a non-full tail chunk, produced zero mismatches.

Measured isolated sort workspace:

| Variant | Peak allocated |
|---|---:|
| Full 280-environment sort | 1246.6 MiB |
| 64-environment chunks | 587.4 MiB |

Chunking saved about 659 MiB of temporary PyTorch storage. It does not reduce PhysX/Warp memory and does not make a shared GPU safe: an exclusive GPU 0 was still required. On a GPU shared with two IsaacLab jobs, the next OOM moved to Warp rendering.

## 4. Initial launch on bayesdl (historical)

The command below was the initial `student-drv11-dagger` launch. The stabilized run and its supervisor are documented in section 10.

```bash
M=/root/bayes-tmp/xiaoyulong/yunhanzheng/maxdr-run/go2-flyball-parkour
E=/root/bayes-tmp/xiaoyulong/yunhanzheng/envs/parkour
export PATH=$E/bin:$PATH
export LD_LIBRARY_PATH=$E/lib
export PYTHONPATH=$M/legged_gym:$M/rsl_rl:/root/bayes-tmp/xiaoyulong/isaacgym/python
export WARP_CACHE_PATH=/root/bayes-tmp/system_caches/.cache/warp

$E/bin/python -u $M/legged_gym/legged_gym/scripts/train.py \
  --task go2_student --use_camera --headless \
  --device cuda:0 --rl_device cuda:0 --num_envs 280 \
  --exptid student-drv11-dagger \
  --resume --resumeid student10000-teacher-dr-v11-10000 \
  --checkpoint 0 --reset_iteration --min_terrain_level 4 \
  --max_iterations 10000 --delay --no_wandb
```

Do not pass `--no_tb`. The run directory is added to the existing TensorBoard aggregation on local port 2025:

```text
http://127.0.0.1:2025
```

Initial exclusive-GPU validation completed two iterations without OOM:

| Iteration | Time | Total timesteps | Terrain level | DR scale |
|---|---:|---:|---:|---:|
| 1 | 12.50 s | 6720 | 4.0 | 1.0 |
| 2 | 15.16 s | 13440 | 4.0 | 1.0 |

The transient GPU-0 reading reached about 22.6 GiB before settling lower, so concurrent jobs should still be avoided.

**This two-iteration result is a smoke test, not a stability claim.** On the following iteration the run stopped in `_apply_parkour_wild_noise` at `torch.where(to_far, ...)`: the allocation request was 62 MiB, only 14.62 MiB remained, and PyTorch had 14.29 GiB reserved. GPU 0 was otherwise idle. Therefore sort chunking alone is not sufficient for the full 280-environment depth-postprocessing batch.

## 5. Initial efficiency priorities (2026-11-28)

1. **Stabilize the whole depth-postprocessing batch before optimizing throughput.** The preferred code change is to process active rows through `_process_depth_rows` in bounded chunks (start with 64), so edge masks, `torch.where`, hole filling and resize all share the same memory cap. Preserve the per-row noise-state ordering and run output/RNG-equivalence tests. As an immediate operational workaround, reduce `--num_envs` from 280 to 224 or 256; this changes samples per iteration and is a stability tradeoff, not a pure speedup.
2. **Profile before changing the observation pipeline.** Set `EP_STEP_TIMING=1` for a short diagnostic run and compare `depth_render`, `depth_post`, simulation and learner time. The CUDA-synchronized profiler changes timing, so use it for attribution rather than final throughput numbers.
3. **Keep cache reuse and GPU exclusivity.** This is the largest startup and reliability improvement and does not change training semantics. Preserve the original cache and verify the geometry checksum after code changes. GPU exclusivity is necessary but was not sufficient for 280 environments.
4. **Keep 64 as the sort-chunk default, then benchmark only after stabilization.** A 128-environment chunk may reduce launch overhead on an exclusive GPU, but it has a larger temporary workspace and must pass the same output-equivalence and memory test before adoption.
5. **Replace the full row sort with bounded top-k only after profiling.** With `pw_hole_prob=0.007`, only the high end of each row is needed. A bounded top-k plus the existing linear interpolation can reduce work substantially, but it needs exact threshold/output comparisons before it can be considered semantics-preserving.
6. **Do not treat allocator settings as the main fix.** In the latest OOM, reserved minus allocated memory was about 1.5 GiB, so fragmentation contributes, but the card was also genuinely full. `max_split_size_mb` may help at the margin; it does not replace bounding the active batch.
7. **Do not trade away the training distribution for speed.** Lowering the 480 x 270 render resolution, disabling PW holes/self-geometry, or deleting curriculum rows changes the student observations or curriculum. Those are separate experiments, not drop-in performance optimizations.

## 6. Removing the four unused easy rows (2026-11-28)

The run never samples rows 0-3 (`min_terrain_level=4`, `resample_min_level=4`), yet they consumed terrain VRAM. `cfg.terrain.build_row_offset = 4` (set only in `Go2StudentCfg.terrain`) drops them from the **physical** grid while every per-level buffer (`env_origins`, `goals`, flyball regions, footholds) stays on the original 0-9 scale: physical row `b` builds curriculum level `b+4`. No `legged_robot.py` change is needed, so every reward/DR gate, spawn draw and promotion/demotion rule still reads levels 4-9 exactly as before. `num_rows` and `--min_terrain_level 4` are unchanged.

Verified by a cold `Terrain` build before restarting:

| quantity | before | after |
|---|---:|---:|
| heightfield | 10300 x 32300 | 6300 x 32300 |
| mesh | 10.05M verts / 20.1M tris | 7.16M verts / 14.33M tris |
| terrain cache pkl | 1.36 GB | 0.87 GB |
| filled levels | 0-9 | 4-9 |

Wall-angle means per built level were 50.06 / 54.87 / 60.18 / 64.86 / 69.96 / 75.04 deg, i.e. the original rows 4-9 (30 + 45*d, d = level/9) within jitter. Levels 0-3 are empty in the metadata arrays, so playback/eval on those levels is no longer meaningful; training never uses them.

Restart result: the previous two attempts died at iteration 3 in `_apply_parkour_wild_noise`; with the trimmed terrain the run passed 20 iterations with no OOM (GPU 0 ~24.0 GiB of 24.56 GiB, ~14 s/iteration). This was only an early OOM check; later divergence and memory growth are documented below.

## 7. DAgger divergence and stabilization (2026-11-29)

DAgger does not backpropagate through the environment reward. Its loss is the L2 action discrepancy against the frozen teacher's deterministic `act_inference` output. Terrain promotion/demotion uses goal count and distance, not reward. Some reward functions also advance task state (WoCoCo FSM, goal/latch logic), so `compute_reward` cannot simply be skipped.

The original `student-drv11-dagger` run diverged around iterations 337-341:

| Iteration | Depth actor loss |
|---|---:|
| 335-336 | ~1.2 |
| 337 | 1.49 |
| 341 | 5.84 |
| 342 | 17.5 |
| 353 | 371 |

At the same time base-contact termination rose from 0.20 to 0.92, episode length collapsed, and terrain level fell from 7.16 to the resampling floor of 4.00. It remained there for more than 680 iterations with low loss but near-zero task progress. This was an actor/encoder representation collapse, not a curriculum-reward failure: the student, not the teacher, rolls out in the environment, and DAgger supplies no recovery distribution after the student enters degenerate states.

The replacement run uses:

| Setting | Value |
|---|---|
| Actor + encoder Adam learning rate | `2e-4` (was `1e-3`) |
| Loss-spike guard | Skip when loss > `2.0 x EMA`; accept the fifth consecutive spike to avoid a permanent stall |
| Gradient clipping | Actor **and encoder**, norm `0.5` |
| Checkpoint interval | 50 iterations |
| DAgger action noise | 0.0 |

The guard has fired in the stabilized run (`loss spike 3.13 vs ema 1.23`), skipping that update. The post-collapse portion of the old run must not be used for reward or curriculum comparisons.

## 8. Exact hurdle-clearance optimization

`_reward_hurdle_clearance` previously ran exact collision geometry for every environment and all eight padded slots before applying the per-environment enable mask. It now:

- returns zero immediately when no environment is enabled;
- gathers enabled environments before collision evaluation and scatters the result back;
- slices away padded hurdle slots using a count cached at initialization;
- caches other static masks and radii.

Randomized parity tests covered per-env subsets, fully disabled batches, scaled `apex_full`, non-per-env alpha, and five seeds. Maximum reward difference was `0.000e+00`. This removed about 24 ms/step while `active_frac` was near zero; the saving becomes proportional to the enabled fraction as the clearance ramp progresses. Early measurements showed a roughly 10-15% iteration-time reduction, with substantial host-load variance.

## 9. Activation checkpointing for the depth backbone

`RecurrentDepthBackbone.forward` now checkpoints `base_backbone(depth_image)` only in training mode with gradients enabled. The deterministic CNN has no BatchNorm or dropout. The full 120-step recurrent graph, DAgger objective, batch size and optimizer step remain unchanged; eval behavior is unchanged. The remote backup is `depth_backbone.py.bak_20261129_ckpt`.

A four-step recurrent parity test confirmed four actual checkpoint calls and reported:

```text
max_output_diff = 0.000e+00
max_grad_diff   = 0.000e+00
```

Initial runtime measurements were encouraging, but they are **not a steady-state memory claim**:

| Observation | Result |
|---|---|
| Around iteration 10 | GPU 0 total ~11.6 GiB; ~9.0-9.2 s/iteration; no OOM |
| Around iteration 40 | Our single GPU-0 process reached ~23.96 GiB |
| Later timing range | Collection 8.8-15.4 s; learning 0.18-0.32 s per iteration |

Checkpointing removes retained CNN activations, but later curriculum/noise/reset phases still drive the GPU close to full. Do not increase environment count based on the early 11.6 GiB reading. A steady-state run must leave at least 1.5 GiB of peak headroom before scaling.

## 10. Current run and operations

The stabilized experiment is:

```text
expid:       student-drv11-dagger-stab280b
num_envs:    280
warm start:  student10000-teacher-dr-v11-10000/model_0.pt
script:      /tmp/run_student_dagger_gpu1.sh
```

Despite its filename, the script probes both physical GPUs. It starts only after one GPU has at least 23.8 GiB free for three samples spaced 20 seconds apart. An OOM returns it to the waiting loop; a non-OOM failure stops the loop so real errors are not hidden. GPU occupancy must still be checked over time: an unattributed ~3.2 GiB process from another PID namespace was observed restarting and moving between GPUs, so one free-GPU snapshot is insufficient.

The run is linked into the existing TensorBoard comparison directory:

```text
legged_gym/logs/tb-compare/student-drv11-dagger-stab280b
  -> ../extreme-parkour/student-drv11-dagger-stab280b
```

TensorBoard is available on port **2025**; the run was verified in the scalars plugin.

## 11. Updated efficiency priorities

1. Split per-step task-state updates from pure reward/logging work; only the former is required every DAgger step.
2. Record allocated/reserved/peak PyTorch memory at rollout end, before backward and after backward, together with active depth/reset rows, noise scale, terrain level and clearance active fraction.
3. Chunk and fuse depth postprocessing, especially PW-hole indexing/sorting and large temporary edge/hole tensors; preserve output and RNG equivalence.
4. Re-run `EP_STEP_TIMING=1` after the checkpointing change and use medians over at least 20 iterations for throughput comparisons.
5. Scale to 384 and then 512 environments only after peak memory is stable. Keep the current 33.6k-sample update batch fixed when isolating throughput effects, while explicitly accounting for any change in rollout/BPTT length.
6. Do not prioritize learner micro-optimizations: collection still consumes more than 97% of iteration time.
