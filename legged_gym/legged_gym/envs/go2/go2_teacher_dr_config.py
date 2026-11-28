# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Teacher config variant: physical DR ranges aligned with DreamRiser
# (arXiv:2306.12712 / "Real-to-Sim-to-Real", IEEE RAL 2026) and DR kept
# full-range from step 0, independent of the terrain curriculum.
#
# Physical DR: ranges tuned for this run, all sampled full-range from step 0
# (4096-equivalent, no curriculum gating).  Floor friction [0.6, 1.25]
# (asRoBallet band, arXiv:2604.24916), restitution [0.0, 0.4], payload [0, 3]
# kg, COM +/-50 mm (DreamRiser, arXiv:2306.12712 / RAL 2026), Kp/Kd +/-5 %,
# motor strength +/-10 %, motor offset +/-0.02 rad.  Everything else (terrain
# curriculum, termination, action-delay latch) is inherited unchanged, so the
# behavioural difference vs. `go2_teacher` is the DR distribution, the fact that
# DR is not scaled by the fleet-mean terrain level, and the single rewards
# override enabling the stage-1 four-foot wall gate.

from .go2_teacher_config import Go2TeacherCfg, Go2TeacherCfgPPO


class Go2TeacherDRCfg(Go2TeacherCfg):
    class env(Go2TeacherCfg.env):
        # Online foothold-table calibration (see legged_robot's _fh_* methods).
        # Clean successes (goal reached + all four planned footholds pressed) pull
        # the per-(row, foot) target toward where the feet actually land.  No
        # per-cell cap (max_delta_m=None), and the table is re-centred on its
        # pre-update mean height, so calibration can raise the footholds but
        # never sink them.  Kept under `env` on purpose: the terrain cache key is
        # derived from cfg.terrain, so tuning these must NOT rebuild the heightfield.
        foothold_adapt_mode = 'adapt'
        foothold_adapt_lr = 0.10
        foothold_adapt_min_samples = 30
        foothold_adapt_max_delta_m = None
        foothold_adapt_keep_mean_height = True
        foothold_adapt_refresh_episodes = 200

    class rewards(Go2TeacherCfg.rewards):
        # Four-foot stage 1: the rear-plant stage also requires both front feet
        # to stay loaded on their wall footholds, so the wall goal is released
        # only after the four-foot stance holds for wococo_stage1_n_persist
        # steps. Applied from LEVEL 0 (rows 0-3 use the wide low-angle foothold
        # table; the gate follows the same per-angle targets). The gate is on top
        # of the unchanged per-foot plan/income (n_con stays rear-pair).
        wococo_stage1_all_four = True
        wococo_stage1_all_four_from_level = 0
        # Continuous pair shaping: the measured policy unloads the fronts before
        # the rears plant (best simultaneous hold = 0 steps), so the gate alone
        # has no gradient toward the four-foot stance. The rear pair was the
        # binding constraint (s1_press ~29.5%), so it gets the same weight.
        wococo_stage1_all_four_front_keep_w = 4.0
        wococo_stage1_all_four_rear_keep_w = 4.0
        # Wider dense-tracking kernel: at 0.20 the term realized only ~1.2% of
        # its cap because the 0.3-0.8 m approach fell outside exp(-d/kappa).
        wococo_foot_track_kappa = 0.30
        # Jitter penalties scaled down ONLY inside the four-foot window: holding
        # four feet needs micro-adjustment, and action_rate+dof_acc were ~7x the
        # entire four-foot shaping budget.
        wococo_stage1_jitter_penalty_scale = 0.5
        # Landing order: the fronts should reach the floor first. A rear-only
        # touchdown that holds >= 3 steps after the 15-step grace is charged once
        # per episode. wococo_contact_pts is scaled by 0.5, so 4.0 reads as -2.0
        # of episode return -- deliberately soft (no termination).
        wococo_landing_rear_first_penalty = 4.0
        # Instantaneous plant-failure early terminations stay OFF. The one-way
        # arming latch (fleet mean level >= 4) handed every env stage1_ground +
        # stage2_overshoot on a single step and drv6 collapsed 3.9 -> 1.2 (iter
        # 1254); at 1500 it simply stopped attempting stage 1. Both kills are gated
        # by this flag, so False disables the pair and leaves the latch inert.
        enable_wococo_plant_fail_termination = False
        # Stall-termination arming: fleet-mean level >= 0 -> active from LEVEL 0.
        # The terrain curriculum is not restored from the teacher checkpoint, so a
        # warm-started run begins at level 0 and this feature is live from step 0.
        wococo_plant_fail_term_arm_mean_level = 0.0

        # Armed termination exemption OFF (teacher default: latch at fleet-mean
        # level >= 6, where body contact / roll / pitch stop terminating). That
        # latch turned wall scraping into a per-step collision sink at drv10
        # iter ~3100 (rew_collision -0.05 -> -0.8, reward -4 -> -26). Keep the
        # original terminal rules at every level.
        enable_wococo_armed_term_exempt = False

        # stage1_ground stall termination (replaces drv9's dense collapse penalty +
        # 70% recovery refund, both removed): once the wall plant collapses (a foot
        # hits the floor during REAR_PLANT), do NOT reset immediately. A stall timer
        # runs; terminate the episode only if the base's horizontal speed stays
        # below 0.5 m/s continuously for >1 s. Speed rising back above the
        # threshold resets the timer; reaching stage 2 (landing) disarms it.
        wococo_stage1_ground_stall_term = True
        wococo_stage1_ground_stall_speed_mps = 0.5
        wococo_stage1_ground_stall_hold_s = 1.0

        # Stage-bonus anneal OFF (start=None -> factor is a constant 1.0). The
        # teacher ramp (fleet-mean level 5 -> 7, one-way latch) cut rew_stage ~10x
        # between drv7 iter ~3400 and ~4750, which then dragged the curriculum from
        # 6.7 back to ~5.3 while the factor stayed parked at 0.115 for the rest of
        # the run. Keeping the one-shot stage bonus at full weight avoids that.
        wococo_stage_anneal_start_mean_level = None

        # Gait regulators for the straight-line behavior. Measured on drv6@1000 at
        # L4: body-frame vy 0.28 m/s mean (peak 0.91), |wz| 0.77 rad/s mean (peak
        # 1.3), body yaw ~11 deg off the travel direction -- while the world-frame
        # path was already straight (+-0.12 m), i.e. the drift is a crab/heading
        # oscillation, not a steering error. Both terms reuse the existing plant
        # exemption (armed & stage < sentinel); no extra gate. The standstill and
        # hard-stop holds stay below the deadband anyway (measured |vy| <= 0.05).
        lateral_vel_deadband_m = 0.10

        class scales(Go2TeacherCfg.rewards.scales):
            # Crab damper. -1.0 on (|vy| - 0.10) costs 0.0036/step at the measured
            # 0.28 m/s (~12% of the full tracking_goal_vel budget, 0.030/step) and
            # 0.016/step at the 0.91 peak.
            lateral_vel = -1.0
            # Heading oscillation damper. 0.0012/step at the measured mean
            # |wz| = 0.77 rad/s; 0.0034 at the 1.3 peak.
            ang_vel_z   = -0.1

    class domain_rand(Go2TeacherCfg.domain_rand):
        # --- Physical parameter ranges (full-range from step 0) ---
        # Floor friction (asRoBallet band): [0.6, 1.25] (was teacher [0.6, 2.0]).
        friction_range = [0.6, 1.25]
        # Restitution (contact bounciness): [0.0, 0.4] (was teacher [0.0, 0.5]).
        restitution_range = [0.0, 0.4]
        # Payload: relative mass offset in kg, [0, 3] (same band as teacher).
        added_mass_range = [0.0, 3.0]
        # COM shift in metres, DreamRiser +/-50 mm (was teacher +/-200 mm).
        added_com_range = [-0.05, 0.05]
        # Per-env, per-joint PD-gain multipliers, +/-5 % (teacher band).
        kp_range = [0.95, 1.05]
        kd_range = [0.95, 1.05]
        # Motor-strength factor, +/-10 % (DreamRiser; was teacher +/-20 %).
        motor_strength_range = [0.9, 1.1]
        # Motor zero-offset, +/-0.02 rad (was teacher +/-0.035 rad).
        motor_offset_range = [-0.02, 0.02]

        # --- DR full-range from step 0, not gated by the terrain curriculum ---
        # dr_lock_to_terrain_level=False makes the per-reset dr_scale block a
        # no-op: self.dr_scale stays at its init value of 1.0, so Kp/Kd /
        # motor-offset / restitution draws are applied at full deviation, the
        # proprio/height noise scale is 1.0, and (with a camera) depth latency
        # samples the full configured range.  The terrain curriculum still
        # schedules geometry difficulty exactly like the teacher.
        dr_lock_to_terrain_level = False
        # Explicitly disable the fleet-mean ramp so a future code-path change
        # cannot silently re-gate DR behind the curriculum.
        dr_ramp_use_mean_level = False
        dr_ramp_start_armed = True


class Go2TeacherDRCfgPPO(Go2TeacherCfgPPO):
    class runner(Go2TeacherCfgPPO.runner):
        experiment_name = "teacher_dr"
