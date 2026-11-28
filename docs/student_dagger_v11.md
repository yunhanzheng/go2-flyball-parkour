# Student DAgger with teacher-dr-v11

Date: 2026-11-28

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

The full student geometry is unchanged:

- 10 rows x 80 columns = **800 terrains**.
- Initial environments are drawn from levels 4 and 5; rows 0-3 are not deleted.
- Geometry checksum: `1978216526`.
- Canonical student cache: `r10xc80_hs0.01_f46daf814289.pkl`.

Terrain-cache keys include source-code hashes. After the on-demand depth changes, the current key `r10xc80_hs0.01_620a3783c04d.pkl` is a symlink to the canonical student cache. The geometry checksum must be checked when reusing a cache; equal row/column counts alone are not sufficient.

A cache hit only avoids Delatin conversion. PhysX mesh/BVH construction and Warp camera initialization still dominate startup. Terrain cropping was tested and reverted; it is not part of this run.

## 3. PW-hole sort chunking

`_apply_pw_holes` computes one quantile threshold per environment. It now processes 64 environments at a time instead of sorting the entire 280 x 480 x 270 batch at once.

This is numerically equivalent: sorting is independent along the environment dimension, thresholds are concatenated in the original order, and the low-frequency noise state is advanced exactly once. A 130-environment equivalence test, including a non-full tail chunk, produced zero mismatches.

Measured isolated sort workspace:

| Variant | Peak allocated |
|---|---:|
| Full 280-environment sort | 1246.6 MiB |
| 64-environment chunks | 587.4 MiB |

Chunking saved about 659 MiB of temporary PyTorch storage. It does not reduce PhysX/Warp memory and does not make a shared GPU safe: an exclusive GPU 0 was still required. On a GPU shared with two IsaacLab jobs, the next OOM moved to Warp rendering.

## 4. Launch on bayesdl

The command below explicitly sets 280 environments so it is reproducible even on branches whose depth-RL experiments default to 1024 camera environments.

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

## 5. Efficiency priorities

1. **Stabilize the whole depth-postprocessing batch before optimizing throughput.** The preferred code change is to process active rows through `_process_depth_rows` in bounded chunks (start with 64), so edge masks, `torch.where`, hole filling and resize all share the same memory cap. Preserve the per-row noise-state ordering and run output/RNG-equivalence tests. As an immediate operational workaround, reduce `--num_envs` from 280 to 224 or 256; this changes samples per iteration and is a stability tradeoff, not a pure speedup.
2. **Profile before changing the observation pipeline.** Set `EP_STEP_TIMING=1` for a short diagnostic run and compare `depth_render`, `depth_post`, simulation and learner time. The CUDA-synchronized profiler changes timing, so use it for attribution rather than final throughput numbers.
3. **Keep cache reuse and GPU exclusivity.** This is the largest startup and reliability improvement and does not change training semantics. Preserve the original cache and verify the geometry checksum after code changes. GPU exclusivity is necessary but was not sufficient for 280 environments.
4. **Keep 64 as the sort-chunk default, then benchmark only after stabilization.** A 128-environment chunk may reduce launch overhead on an exclusive GPU, but it has a larger temporary workspace and must pass the same output-equivalence and memory test before adoption.
5. **Replace the full row sort with bounded top-k only after profiling.** With `pw_hole_prob=0.007`, only the high end of each row is needed. A bounded top-k plus the existing linear interpolation can reduce work substantially, but it needs exact threshold/output comparisons before it can be considered semantics-preserving.
6. **Do not treat allocator settings as the main fix.** In the latest OOM, reserved minus allocated memory was about 1.5 GiB, so fragmentation contributes, but the card was also genuinely full. `max_split_size_mb` may help at the margin; it does not replace bounding the active batch.
7. **Do not trade away the training distribution for speed.** Lowering the 480 x 270 render resolution, disabling PW holes/self-geometry, or deleting curriculum rows changes the student observations or curriculum. Those are separate experiments, not drop-in performance optimizations.
