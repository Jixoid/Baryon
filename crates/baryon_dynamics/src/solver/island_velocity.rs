// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::coloring::{COLORING_THRESHOLD, ColorBuckets, apply_permutation_in_place, color_constraints_into};
use super::contact::{
	ContactBatch4Pool, ContactBatch8Pool, prestep_contact, solve_contact_velocity, solve_contact_velocity_4wide,
	solve_contact_velocity_8wide, warm_start_contact_core,
};
use super::joints::{
	PrecomputedJoint, evaluate_joint_reactions_and_breakage, precompute_joint, prepare_and_warm_start_joint,
	solve_joint_velocity,
};
use super::pcg::{
	prepare_ball_socket_velocity_pcg, prepare_distance_velocity_pcg, solve_ball_socket_velocity_pcg,
	solve_distance_velocity_pcg,
};
use super::types::{
	BucketBatchRange, IslandWork, PrecomputedManifold, SolverBody, SolverVel,
};
#[cfg(feature = "parallel")]
use super::types::{AtomicSolverInvInertia, AtomicSolverPose, AtomicSolverVel, SpinBarrier, WorkerBucketRange};
use crate::joint::{Joint, JointKind};
use baryon_collision::ContactManifold;
use baryon_core::{BodyState, BodyType, LockAxis, MassPropsCold, PhysicsConstants};
#[cfg(feature = "parallel")]
use baryon_math::{Pose, integrate_quat_delta};
#[cfg(feature = "parallel")]
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::time::Instant;

#[cfg(feature = "parallel")]
use super::coloring::{MIN_COOP_BUCKET_SIZE, MIN_RAYON_BUCKET_SIZE, MIN_RAYON_CHUNK_SIZE};
#[cfg(feature = "parallel")]
use super::contact::{
	NgsBatch4, NgsBatch8, NgsManifold, build_ngs_manifold_atomic, solve_contact_velocity_4wide_atomic,
	solve_contact_velocity_8wide_atomic, solve_contact_velocity_atomic, solve_ngs_batch4_atomic,
	solve_ngs_batch8_atomic, solve_ngs_manifold_atomic_inv_i, warm_start_contact_atomic,
};
#[cfg(feature = "parallel")]
use super::joints::{prepare_and_warm_start_joint_atomic, solve_joint_velocity_atomic};

/// Context passed to fuse velocity solving, pose prediction, and NGS solving into one `rayon::scope`.
#[cfg(feature = "parallel")]
pub(super) struct FusedNgsContext<'a> {
	pub(super) masses_cold: &'a [MassPropsCold],
	pub(super) states: &'a [BodyState],
	pub(super) position_iterations: usize,
}

#[derive(Clone)]
struct ColoredJoint {
	orig_j_idx: usize,
	ia: usize,
	ib: usize,
	joint: Joint,
}

#[cfg(feature = "parallel")]
#[inline]
fn sync_vels_to_atomic(vels: &[SolverVel], atomic_vels: &mut Vec<AtomicSolverVel>) {
	if atomic_vels.len() < vels.len() {
		atomic_vels.resize_with(vels.len(), AtomicSolverVel::default);
	}
	for (v, av) in vels.iter().zip(atomic_vels[..vels.len()].iter_mut()) {
		av.store_mut(v.linear, v.angular);
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn sync_atomic_vels_to_vels(bodies: &[SolverBody], atomic_vels: &mut [AtomicSolverVel], vels: &mut [SolverVel]) {
	for ((sb, av), v) in bodies
		.iter()
		.zip(atomic_vels[..bodies.len()].iter_mut())
		.zip(vels.iter_mut())
	{
		if sb.is_dynamic {
			let (lin, ang) = av.load_mut();
			v.linear = lin;
			v.angular = ang;
		}
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn ensure_atomic_vels(vels_in_atomic: &mut bool, vels: &[SolverVel], atomic_vels: &mut Vec<AtomicSolverVel>) {
	if !*vels_in_atomic {
		sync_vels_to_atomic(vels, atomic_vels);
		*vels_in_atomic = true;
	}
}

#[cfg(feature = "parallel")]
#[inline]
fn ensure_solver_vels(
	vels_in_atomic: &mut bool,
	bodies: &[SolverBody],
	atomic_vels: &mut [AtomicSolverVel],
	vels: &mut [SolverVel],
) {
	if *vels_in_atomic {
		sync_atomic_vels_to_vels(bodies, atomic_vels, vels);
		*vels_in_atomic = false;
	}
}

#[inline]
pub(super) fn apply_body_cleanup(sb: &SolverBody, v: &mut SolverVel) {
	if !sb.is_dynamic {
		return;
	}
	if !sb.locked_axes.is_empty() {
		if sb.locked_axes.contains(LockAxis::LINEAR_X) {
			v.linear.x = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::LINEAR_Y) {
			v.linear.y = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::LINEAR_Z) {
			v.linear.z = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::ANGULAR_X) {
			v.angular.x = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::ANGULAR_Y) {
			v.angular.y = 0.0;
		}
		if sb.locked_axes.contains(LockAxis::ANGULAR_Z) {
			v.angular.z = 0.0;
		}
	}
	if v.linear.length_squared() < PhysicsConstants::VELOCITY_DEAD_ZONE_SQ {
		v.linear = baryon_math::Vec3::ZERO;
	}
	if v.angular.length_squared() < PhysicsConstants::VELOCITY_DEAD_ZONE_SQ {
		v.angular = baryon_math::Vec3::ZERO;
	}
}

#[inline]
fn warm_start_contact_serial(pm: &PrecomputedManifold, bodies: &[SolverBody], vels: &mut [SolverVel]) {
	if pm.idx_a == pm.idx_b {
		return;
	}
	let ba = &bodies[pm.idx_a];
	let bb = &bodies[pm.idx_b];
	let mut va = vels[pm.idx_a].linear;
	let mut wa = vels[pm.idx_a].angular;
	let mut vb = vels[pm.idx_b].linear;
	let mut wb = vels[pm.idx_b].angular;
	warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
	if ba.is_dynamic {
		vels[pm.idx_a].linear = va;
		vels[pm.idx_a].angular = wa;
	}
	if bb.is_dynamic {
		vels[pm.idx_b].linear = vb;
		vels[pm.idx_b].angular = wb;
	}
}

fn pack_contact_buckets(
	ranges: &[(usize, usize)],
	cached: &[PrecomputedManifold],
	bodies: &[SolverBody],
	batches8: &mut ContactBatch8Pool,
	batches4: &mut ContactBatch4Pool,
	bucket_batch_ranges: &mut Vec<BucketBatchRange>,
) {
	bucket_batch_ranges.clear();
	bucket_batch_ranges.reserve(ranges.len());
	for &(start, end) in ranges {
		let len = end - start;
		let full8 = len / 8;
		let rem = len % 8;
		let full4 = rem / 4;

		let b8_start = batches8.batches.len();
		for i in 0..full8 {
			let base = start + i * 8;
			let slice = &cached[base..base + 8];
			batches8.push(
				[
					&slice[0], &slice[1], &slice[2], &slice[3], &slice[4], &slice[5], &slice[6], &slice[7],
				],
				bodies,
			);
		}
		let b8_end = batches8.batches.len();

		let b4_start = batches4.batches.len();
		let base4 = start + full8 * 8;
		for i in 0..full4 {
			let base = base4 + i * 4;
			let slice = &cached[base..base + 4];
			batches4.push([&slice[0], &slice[1], &slice[2], &slice[3]], bodies);
		}
		let b4_end = batches4.batches.len();

		let tail_start = base4 + full4 * 4;
		bucket_batch_ranges.push(BucketBatchRange {
			b8_start,
			b8_end,
			b4_start,
			b4_end,
			tail_start,
			tail_end: end,
		});
	}
}

#[allow(clippy::too_many_lines)]
#[cfg_attr(not(feature = "parallel"), allow(unused_variables, unused_mut))]
pub(super) fn solve_single_island_velocities(
	work: &mut IslandWork,
	store_manifolds: &[ContactManifold],
	delta_time: f32,
	velocity_iterations: usize,
	thread_count: usize,
	allow_cooperative_barrier: bool,
	#[cfg(feature = "parallel")] fused_ngs: Option<FusedNgsContext<'_>>,
) {
	work.last_vel_coloring_ms = 0.0;
	work.last_vel_color_buckets = 0;
	work.last_ngs_coloring_ms = 0.0;
	work.last_ngs_color_buckets = 0;
	work.fused_vel_and_ngs = false;
	let inv_dt = if delta_time > 1e-6 { delta_time.recip() } else { 0.0 };

	let active_count = work
		.manifold_store_indices
		.iter()
		.filter(|&&si| {
			let m = &store_manifolds[si];
			!m.is_trigger_pair && m.contact_count > 0
		})
		.count();

	#[cfg(feature = "parallel")]
	let mut atomic_vels = core::mem::take(&mut work.atomic_vels);
	#[cfg(not(feature = "parallel"))]
	let mut atomic_vels: Vec<()> = Vec::new();
	let mut vels_in_atomic = false;
	let mut cached = core::mem::take(&mut work.cached_contacts);
	cached.clear();
	let mut batches8 = core::mem::take(&mut work.batches8);
	let mut batches4 = core::mem::take(&mut work.batches4);
	let mut bucket_batch_ranges = core::mem::take(&mut work.bucket_batch_ranges);
	batches8.clear();
	batches4.clear();
	bucket_batch_ranges.clear();
	let mut contact_colors = core::mem::take(&mut work.contact_colors);
	let mut coloring_scratch = core::mem::take(&mut work.coloring_scratch);
	let has_joints = !work.joints.is_empty();
	#[cfg(feature = "parallel")]
	let mut use_coop_contact_scope = false;
	#[cfg(feature = "parallel")]
	let mut coop_num_workers = 1usize;

	let eff_coloring_threshold = COLORING_THRESHOLD;
	let has_contact_colors: bool = if active_count < eff_coloring_threshold {
		contact_colors.clear();
		cached.reserve(active_count);
		for (m_idx, &si) in work.manifold_store_indices.iter().enumerate() {
			let m = &store_manifolds[si];
			if m.is_trigger_pair || m.contact_count == 0 {
				continue;
			}
			let (idx_a, idx_b) = work.manifold_indices[m_idx];
			let (ba, bb) = (&work.bodies[idx_a], &work.bodies[idx_b]);
			let (va, vb) = (&work.vels[idx_a], &work.vels[idx_b]);
			cached.push(prestep_contact(m, si, idx_a, idx_b, ba, bb, va, vb, inv_dt));
		}

		for pm in &cached {
			warm_start_contact_serial(pm, &work.bodies, &mut work.vels);
		}
		false
	} else {
		let t_col0 = Instant::now();
		color_constraints_into(
			work.bodies.len(),
			|idx| work.bodies[idx].is_dynamic,
			work.manifold_indices
				.iter()
				.enumerate()
				.filter(|&(m_idx, _)| {
					let m = &store_manifolds[work.manifold_store_indices[m_idx]];
					!m.is_trigger_pair && m.contact_count > 0
				})
				.map(|(m_idx, &pair)| (m_idx, pair)),
			active_count,
			&mut coloring_scratch,
			&mut contact_colors,
		);
		work.last_vel_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
		work.last_vel_color_buckets += contact_colors.ranges.len();

		let total_ms = work.manifold_store_indices.len();
		let mut perm = core::mem::take(&mut work.perm);
		perm.clear();
		perm.reserve(total_ms);
		perm.extend_from_slice(&contact_colors.order);
		if active_count < total_ms {
			for (m_idx, &si) in work.manifold_store_indices.iter().enumerate() {
				let m = &store_manifolds[si];
				if m.is_trigger_pair || m.contact_count == 0 {
					perm.push(m_idx);
				}
			}
		}
		apply_permutation_in_place(
			&mut work.manifold_store_indices,
			&mut work.manifold_indices,
			&perm,
			&mut coloring_scratch.perm_dest,
		);
		work.perm = perm;

		cached.resize(active_count, PrecomputedManifold::default());

		#[cfg(feature = "parallel")]
		if thread_count > 1 && active_count >= MIN_RAYON_BUCKET_SIZE {
			let chunk = active_count.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
			let bodies_ref = &work.bodies;
			let vels_ref = &work.vels;
			work.manifold_store_indices[..active_count]
				.par_chunks(chunk)
				.zip(work.manifold_indices[..active_count].par_chunks(chunk))
				.zip(cached[..active_count].par_chunks_mut(chunk))
				.for_each(|((sis, idxs), pms)| {
					for ((&si, &(ia, ib)), pm) in sis.iter().zip(idxs.iter()).zip(pms.iter_mut()) {
						*pm = prestep_contact(
							&store_manifolds[si],
							si,
							ia,
							ib,
							&bodies_ref[ia],
							&bodies_ref[ib],
							&vels_ref[ia],
							&vels_ref[ib],
							inv_dt,
						);
					}
				});
		} else {
			for i in 0..active_count {
				let si = work.manifold_store_indices[i];
				let (ia, ib) = work.manifold_indices[i];
				cached[i] = prestep_contact(
					&store_manifolds[si],
					si,
					ia,
					ib,
					&work.bodies[ia],
					&work.bodies[ib],
					&work.vels[ia],
					&work.vels[ib],
					inv_dt,
				);
			}
		}
		#[cfg(not(feature = "parallel"))]
		for i in 0..active_count {
			let si = work.manifold_store_indices[i];
			let (ia, ib) = work.manifold_indices[i];
			cached[i] = prestep_contact(
				&store_manifolds[si],
				si,
				ia,
				ib,
				&work.bodies[ia],
				&work.bodies[ib],
				&work.vels[ia],
				&work.vels[ib],
				inv_dt,
			);
		}
		
		#[cfg(feature = "parallel")]
		{
			let max_useful_workers = (contact_colors.max_bucket_len / 128).clamp(1, 6);
			coop_num_workers = thread_count
				.min(rayon::current_num_threads())
				.min(max_useful_workers)
				.max(1);
			use_coop_contact_scope = !has_joints
				&& allow_cooperative_barrier
				&& coop_num_workers > 1
				&& velocity_iterations > 0
				&& contact_colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE;
		}

		#[cfg(feature = "parallel")]
		if !use_coop_contact_scope {
			if thread_count > 1 && contact_colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE {
				ensure_atomic_vels(&mut vels_in_atomic, &work.vels, &mut atomic_vels);
				let bodies_ref: &[SolverBody] = &work.bodies;
				let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
				for &(start, end) in &contact_colors.ranges {
					let len = end - start;
					if len >= MIN_RAYON_BUCKET_SIZE {
						let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
						cached[start..end].par_chunks(chunk).for_each(|pms| {
							for pm in pms {
								warm_start_contact_atomic(pm, bodies_ref, vels_ref);
							}
						});
					} else {
						for pm in &cached[start..end] {
							warm_start_contact_atomic(pm, bodies_ref, vels_ref);
						}
					}
				}
			} else {
				for &(start, end) in &contact_colors.ranges {
					for pm in &cached[start..end] {
						warm_start_contact_serial(pm, &work.bodies, &mut work.vels);
					}
				}
			}
		}
		#[cfg(not(feature = "parallel"))]
		for &(start, end) in &contact_colors.ranges {
			for pm in &cached[start..end] {
				warm_start_contact_serial(pm, &work.bodies, &mut work.vels);
			}
		}
		true
	};

	#[cfg(feature = "parallel")]
	let use_par_joint_contacts = has_joints
		&& has_contact_colors
		&& thread_count > 1
		&& contact_colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE;
	#[cfg(not(feature = "parallel"))]
	let use_par_joint_contacts = false;

	#[cfg(feature = "parallel")]
	let pack_here = has_contact_colors && !use_coop_contact_scope && !use_par_joint_contacts;
	#[cfg(not(feature = "parallel"))]
	let pack_here = has_contact_colors;

	if pack_here {
		pack_contact_buckets(
			&contact_colors.ranges,
			&cached,
			&work.bodies,
			&mut batches8,
			&mut batches4,
			&mut bucket_batch_ranges,
		);
	}

	if has_joints {
		if work.joints.len() < COLORING_THRESHOLD {
			#[cfg(feature = "parallel")]
			ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
			for (j_idx, (_, joint)) in work.joints.iter_mut().enumerate() {
				let (ia, ib) = work.joint_indices[j_idx];
				prepare_and_warm_start_joint(joint, &work.bodies, &mut work.vels, ia, ib, delta_time);
			}
		} else {
			let t_col0 = Instant::now();
			let mut ws_colors = ColorBuckets::default();
			color_constraints_into(
				work.bodies.len(),
				|idx| work.bodies[idx].is_dynamic,
				work.joint_indices.iter().copied().enumerate(),
				work.joints.len(),
				&mut coloring_scratch,
				&mut ws_colors,
			);
			work.last_vel_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
			// Permute joints & indices in-place once so every color bucket is contiguous without cloning Joint structs.
			apply_permutation_in_place(
				&mut work.joints,
				&mut work.joint_indices,
				&ws_colors.order,
				&mut coloring_scratch.perm_dest,
			);
			#[cfg(feature = "parallel")]
			if thread_count > 1 && ws_colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE {
				ensure_atomic_vels(&mut vels_in_atomic, &work.vels, &mut atomic_vels);
				let bodies_ref: &[SolverBody] = &work.bodies;
				let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
				for &(start, end) in &ws_colors.ranges {
					let len = end - start;
					if len >= MIN_RAYON_BUCKET_SIZE {
						let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
						work.joints[start..end]
							.par_chunks_mut(chunk)
							.zip(work.joint_indices[start..end].par_chunks(chunk))
							.for_each(|(js, idxs)| {
								for ((_, joint), &(ia, ib)) in js.iter_mut().zip(idxs.iter()) {
									prepare_and_warm_start_joint_atomic(
										joint, ia, ib, bodies_ref, vels_ref, delta_time,
									);
								}
							});
					} else {
						for ((_, joint), &(ia, ib)) in work.joints[start..end]
							.iter_mut()
							.zip(work.joint_indices[start..end].iter())
						{
							prepare_and_warm_start_joint_atomic(joint, ia, ib, bodies_ref, vels_ref, delta_time);
						}
					}
				}
			} else {
				ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
				for &(start, end) in &ws_colors.ranges {
					for ((_, joint), &(ia, ib)) in work.joints[start..end]
						.iter_mut()
						.zip(work.joint_indices[start..end].iter())
					{
						prepare_and_warm_start_joint(joint, &work.bodies, &mut work.vels, ia, ib, delta_time);
					}
				}
			}
			#[cfg(not(feature = "parallel"))]
			for &(start, end) in &ws_colors.ranges {
				for ((_, joint), &(ia, ib)) in work.joints[start..end]
					.iter_mut()
					.zip(work.joint_indices[start..end].iter())
				{
					prepare_and_warm_start_joint(joint, &work.bodies, &mut work.vels, ia, ib, delta_time);
				}
			}
		}

		// Precompute effective-mass matrices / axes ONCE before velocity iterations.
		work.precomputed_joints.clear();
		work.precomputed_joints.reserve(work.joints.len());
		for (j_idx, (_, joint)) in work.joints.iter().enumerate() {
			let (ia, ib) = work.joint_indices[j_idx];
			work.precomputed_joints.push(precompute_joint(
				joint,
				&work.bodies[ia],
				&work.bodies[ib],
				delta_time,
			));
		}

		let raw_bs_count = work
			.joints
			.iter()
			.filter(|(_, j)| j.common.is_enabled && !j.common.is_broken && matches!(j.kind, JointKind::BallSocket { .. }))
			.count();
		let raw_dist_count = work
			.joints
			.iter()
			.filter(|(_, j)| {
				j.common.is_enabled
					&& !j.common.is_broken
					&& matches!(j.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99)
			})
			.count();
		let use_bs_pcg = raw_bs_count >= 2;
		let use_dist_pcg = raw_dist_count >= 2;

		let mut non_pcg_orig_indices: Vec<usize> = Vec::new();
		for (j_idx, (_, joint)) in work.joints.iter().enumerate() {
			if !joint.common.is_enabled || joint.common.is_broken {
				continue;
			}
			if use_bs_pcg && matches!(joint.kind, JointKind::BallSocket { .. }) {
				continue;
			}
			if use_dist_pcg && matches!(joint.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99) {
				continue;
			}
			non_pcg_orig_indices.push(j_idx);
		}

		let mut non_pcg_colored: Option<(ColorBuckets, Vec<ColoredJoint>)> =
			if non_pcg_orig_indices.len() >= COLORING_THRESHOLD {
				let t_col0 = Instant::now();
				let mut colors = ColorBuckets::default();
				color_constraints_into(
					work.bodies.len(),
					|idx| work.bodies[idx].is_dynamic,
					non_pcg_orig_indices
						.iter()
						.map(|&j_idx| (j_idx, work.joint_indices[j_idx])),
					non_pcg_orig_indices.len(),
					&mut coloring_scratch,
					&mut colors,
				);
				work.last_vel_coloring_ms += t_col0.elapsed().as_secs_f64() * 1000.0;
				work.last_vel_color_buckets += colors.ranges.len();
				let items: Vec<ColoredJoint> = colors
					.order
					.iter()
					.map(|&orig_j_idx| {
						let (ia, ib) = work.joint_indices[orig_j_idx];
						ColoredJoint {
							orig_j_idx,
							ia,
							ib,
							joint: work.joints[orig_j_idx].1.clone(),
						}
					})
					.collect();
				Some((colors, items))
			} else {
				None
			};

		let mut scratch = core::mem::take(&mut work.pcg_scratch);
		if use_bs_pcg {
			prepare_ball_socket_velocity_pcg(&work.joints, &work.joint_indices, &work.bodies, &mut scratch);
		}
		if use_dist_pcg {
			prepare_distance_velocity_pcg(&work.joints, &work.joint_indices, &work.bodies, &mut scratch);
		}
		let pre_joints: &[PrecomputedJoint] = &work.precomputed_joints;

		// Pack conflict-free ConeTwist joints inside each color bucket into 4-wide SoA SIMD batches.
		let mut ct_batches4 = core::mem::take(&mut work.cone_twist_batches4);
		ct_batches4.clear();
		let mut ct_bucket_ranges: Vec<core::ops::Range<usize>> = Vec::new();
		let mut ct_scalar_tails: Vec<Vec<usize>> = Vec::new();
		if let Some((ref colors, ref items)) = non_pcg_colored {
			ct_bucket_ranges.reserve(colors.ranges.len());
			ct_scalar_tails.reserve(colors.ranges.len());
			let mut pending_ct = [0usize; 4];
			for &(start, end) in &colors.ranges {
				let b_start = ct_batches4.batches.len();
				let mut scalar_tail = Vec::new();
				let mut pending_len = 0usize;
				for (offset, cj) in items[start..end].iter().enumerate() {
					let is_ct = matches!(cj.joint.kind, JointKind::ConeTwist { .. });
					if is_ct {
						pending_ct[pending_len] = cj.orig_j_idx;
						pending_len += 1;
						if pending_len == 4 {
							if !ct_batches4.push_4(
								pending_ct,
								&work.joints,
								&work.joint_indices,
								pre_joints,
								&work.bodies,
							) {
								// Push back as scalar offsets if any lane wasn't SIMD-eligible.
								for &oj in &pending_ct {
									if let Some(pos) = items[start..end].iter().position(|x| x.orig_j_idx == oj) {
										scalar_tail.push(start + pos);
									}
								}
							}
							pending_len = 0;
						}
					} else {
						scalar_tail.push(start + offset);
					}
				}
				for k in 0..pending_len {
					let oj = pending_ct[k];
					if let Some(pos) = items[start..end].iter().position(|x| x.orig_j_idx == oj) {
						scalar_tail.push(start + pos);
					}
				}
				let _ = pending_len;
				ct_bucket_ranges.push(b_start..ct_batches4.batches.len());
				ct_scalar_tails.push(scalar_tail);
			}
		}
		let use_ct_simd = !ct_batches4.batches.is_empty();

		#[cfg(feature = "parallel")]
		let mut par_contact_workers: Option<(
			usize,
			Vec<ContactBatch8Pool>,
			Vec<ContactBatch4Pool>,
			Vec<Vec<WorkerBucketRange>>,
			Vec<PrecomputedManifold>,
			Vec<(usize, usize)>,
		)> = if use_par_joint_contacts {
			let max_useful_workers = (contact_colors.max_bucket_len / 128).clamp(1, 6);
			let num_workers = thread_count
				.min(rayon::current_num_threads())
				.min(max_useful_workers)
				.max(1);
			if num_workers > 1 {
				let mut worker_batches8 = core::mem::take(&mut work.worker_batches8);
				let mut worker_batches4 = core::mem::take(&mut work.worker_batches4);
				let mut worker_bucket_ranges = core::mem::take(&mut work.worker_bucket_ranges);
				let mut tail_contacts = core::mem::take(&mut work.tail_contacts);
				let mut worker_tail_ranges = core::mem::take(&mut work.worker_tail_ranges);
				if worker_batches8.len() < num_workers {
					worker_batches8.resize_with(num_workers, ContactBatch8Pool::default);
				}
				if worker_batches4.is_empty() {
					worker_batches4.resize_with(1, ContactBatch4Pool::default);
				}
				if worker_bucket_ranges.len() < num_workers {
					worker_bucket_ranges.resize_with(num_workers, Vec::new);
				}
				for wb in &mut worker_batches8 {
					wb.clear();
				}
				worker_batches4[0].clear();
				for wr in &mut worker_bucket_ranges {
					wr.clear();
				}
				tail_contacts.clear();
				worker_tail_ranges.clear();
				worker_tail_ranges.reserve(contact_colors.ranges.len());
				let num_buckets = contact_colors.ranges.len();
				for wr in &mut worker_bucket_ranges {
					wr.resize(num_buckets, WorkerBucketRange::default());
				}
				let bodies_ref: &[SolverBody] = &work.bodies;
				for (b_idx, &(start, end)) in contact_colors.ranges.iter().enumerate() {
					let len = end - start;
					let full8 = len / 8;
					let full4 = (len % 8) / 4;
					for tid in 0..num_workers {
						let lo = (tid * full8) / num_workers;
						let hi = ((tid + 1) * full8) / num_workers;
						let b8_start = worker_batches8[tid].batches.len();
						for i in lo..hi {
							let base = start + i * 8;
							let sl = &cached[base..base + 8];
							worker_batches8[tid].push(
								[&sl[0], &sl[1], &sl[2], &sl[3], &sl[4], &sl[5], &sl[6], &sl[7]],
								bodies_ref,
							);
						}
						worker_bucket_ranges[tid][b_idx].b8_start = b8_start;
						worker_bucket_ranges[tid][b_idx].b8_end = worker_batches8[tid].batches.len();
					}
					let b4_start = worker_batches4[0].batches.len();
					let base4 = start + full8 * 8;
					for i in 0..full4 {
						let base = base4 + i * 4;
						let sl = &cached[base..base + 4];
						worker_batches4[0].push([&sl[0], &sl[1], &sl[2], &sl[3]], bodies_ref);
					}
					worker_bucket_ranges[0][b_idx].b4_start = b4_start;
					worker_bucket_ranges[0][b_idx].b4_end = worker_batches4[0].batches.len();
					let tail_start = base4 + full4 * 4;
					let t_start = tail_contacts.len();
					tail_contacts.extend(cached[tail_start..end].iter().cloned());
					worker_tail_ranges.push((t_start, tail_contacts.len()));
				}
				Some((
					num_workers,
					worker_batches8,
					worker_batches4,
					worker_bucket_ranges,
					tail_contacts,
					worker_tail_ranges,
				))
			} else {
				pack_contact_buckets(
					&contact_colors.ranges,
					&cached,
					&work.bodies,
					&mut batches8,
					&mut batches4,
					&mut bucket_batch_ranges,
				);
				None
			}
		} else {
			None
		};

		for _ in 0..velocity_iterations {
			#[cfg(feature = "parallel")]
			if let Some((
				num_workers,
				ref mut wb8_all,
				ref mut wb4_all,
				ref wr_all,
				ref mut tail_contacts,
				ref tail_ranges,
			)) = par_contact_workers
			{
				ensure_atomic_vels(&mut vels_in_atomic, &work.vels, &mut atomic_vels);
				solve_contact_buckets_parallel(
					num_workers,
					wb8_all,
					&mut wb4_all[0],
					wr_all,
					tail_contacts,
					tail_ranges,
					&work.bodies,
					&atomic_vels[..work.bodies.len()],
					true,
				);
			} else {
				solve_contact_buckets(
					&mut cached,
					has_contact_colors.then_some(&contact_colors),
					&mut batches8,
					&mut batches4,
					&bucket_batch_ranges,
					&work.bodies,
					&mut work.vels,
					&mut atomic_vels,
					&mut vels_in_atomic,
					true,
					thread_count,
				);
			}
			#[cfg(not(feature = "parallel"))]
			solve_contact_buckets(
				&mut cached,
				has_contact_colors.then_some(&contact_colors),
				&mut batches8,
				&mut batches4,
				&bucket_batch_ranges,
				&work.bodies,
				&mut work.vels,
				&mut atomic_vels,
				&mut vels_in_atomic,
				true,
				thread_count,
			);

			if use_bs_pcg {
				#[cfg(feature = "parallel")]
				ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
				solve_ball_socket_velocity_pcg(&mut work.joints, &work.bodies, &mut work.vels, &mut scratch);
			}
			if use_dist_pcg {
				#[cfg(feature = "parallel")]
				ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
				solve_distance_velocity_pcg(&mut work.joints, &work.bodies, &mut work.vels, &mut scratch);
			}

			if let Some((ref colors, ref mut items)) = non_pcg_colored {
				#[cfg(feature = "parallel")]
				if thread_count > 1 && colors.max_bucket_len >= MIN_RAYON_BUCKET_SIZE {
					ensure_atomic_vels(&mut vels_in_atomic, &work.vels, &mut atomic_vels);
					let bodies_ref: &[SolverBody] = &work.bodies;
					let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
					for &(start, end) in &colors.ranges {
						let len = end - start;
						if len >= MIN_RAYON_BUCKET_SIZE {
							let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
							items[start..end].par_chunks_mut(chunk).for_each(|js| {
								for cj in js {
									solve_joint_velocity_atomic(
										&mut cj.joint,
										&pre_joints[cj.orig_j_idx],
										cj.ia,
										cj.ib,
										bodies_ref,
										vels_ref,
										delta_time,
									);
								}
							});
						} else {
							for cj in &mut items[start..end] {
								solve_joint_velocity_atomic(
									&mut cj.joint,
									&pre_joints[cj.orig_j_idx],
									cj.ia,
									cj.ib,
									bodies_ref,
									vels_ref,
									delta_time,
								);
							}
						}
					}
				} else if use_ct_simd {
					ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
					for b_idx in 0..colors.ranges.len() {
						ct_batches4.solve_range(ct_bucket_ranges[b_idx].clone(), &mut work.vels);
						for &item_idx in &ct_scalar_tails[b_idx] {
							let cj = &mut items[item_idx];
							solve_joint_velocity(
								&mut cj.joint,
								&pre_joints[cj.orig_j_idx],
								&work.bodies,
								&mut work.vels,
								cj.ia,
								cj.ib,
								delta_time,
							);
						}
					}
				} else {
					ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
					for &(start, end) in &colors.ranges {
						for cj in &mut items[start..end] {
							solve_joint_velocity(
								&mut cj.joint,
								&pre_joints[cj.orig_j_idx],
								&work.bodies,
								&mut work.vels,
								cj.ia,
								cj.ib,
								delta_time,
							);
						}
					}
				}
				#[cfg(not(feature = "parallel"))]
				for &(start, end) in &colors.ranges {
					for cj in &mut items[start..end] {
						solve_joint_velocity(
							&mut cj.joint,
							&pre_joints[cj.orig_j_idx],
							&work.bodies,
							&mut work.vels,
							cj.ia,
							cj.ib,
							delta_time,
						);
					}
				}
			} else if !non_pcg_orig_indices.is_empty() {
				#[cfg(feature = "parallel")]
				ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
				for &j_idx in &non_pcg_orig_indices {
					let (ia, ib) = work.joint_indices[j_idx];
					solve_joint_velocity(
						&mut work.joints[j_idx].1,
						&pre_joints[j_idx],
						&work.bodies,
						&mut work.vels,
						ia,
						ib,
						delta_time,
					);
				}
			}
		}

		if let Some((_, items)) = non_pcg_colored {
			for cj in items {
				work.joints[cj.orig_j_idx].1 = cj.joint;
			}
		}
		if use_ct_simd {
			ct_batches4.writeback_all(&mut work.joints);
		}
		work.cone_twist_batches4 = ct_batches4;

		for _ in 0..2 {
			#[cfg(feature = "parallel")]
			if let Some((
				num_workers,
				ref mut wb8_all,
				ref mut wb4_all,
				ref wr_all,
				ref mut tail_contacts,
				ref tail_ranges,
			)) = par_contact_workers
			{
				ensure_atomic_vels(&mut vels_in_atomic, &work.vels, &mut atomic_vels);
				solve_contact_buckets_parallel(
					num_workers,
					wb8_all,
					&mut wb4_all[0],
					wr_all,
					tail_contacts,
					tail_ranges,
					&work.bodies,
					&atomic_vels[..work.bodies.len()],
					false,
				);
			} else {
				solve_contact_buckets(
					&mut cached,
					has_contact_colors.then_some(&contact_colors),
					&mut batches8,
					&mut batches4,
					&bucket_batch_ranges,
					&work.bodies,
					&mut work.vels,
					&mut atomic_vels,
					&mut vels_in_atomic,
					false,
					thread_count,
				);
			}
			#[cfg(not(feature = "parallel"))]
			solve_contact_buckets(
				&mut cached,
				has_contact_colors.then_some(&contact_colors),
				&mut batches8,
				&mut batches4,
				&bucket_batch_ranges,
				&work.bodies,
				&mut work.vels,
				&mut atomic_vels,
				&mut vels_in_atomic,
				false,
				thread_count,
			);
		}

		#[cfg(feature = "parallel")]
		if let Some((
			_num_workers,
			worker_batches8,
			worker_batches4,
			worker_bucket_ranges,
			tail_contacts,
			worker_tail_ranges,
		)) = par_contact_workers
		{
			work.worker_batches8 = worker_batches8;
			work.worker_batches4 = worker_batches4;
			work.worker_bucket_ranges = worker_bucket_ranges;
			work.tail_contacts = tail_contacts;
			work.worker_tail_ranges = worker_tail_ranges;
		}

		evaluate_joint_reactions_and_breakage(
			&mut work.joints,
			&work.joint_indices,
			&work.bodies,
			delta_time,
			&mut work.broken_events,
		);

		work.pcg_scratch = scratch;
	} else {
		#[cfg(feature = "parallel")]
		let mut ran_coop = false;
		#[cfg(feature = "parallel")]
		if use_coop_contact_scope {
			let num_workers = coop_num_workers;
			if num_workers > 1 {
				ensure_atomic_vels(&mut vels_in_atomic, &work.vels, &mut atomic_vels);
				let mut worker_batches8 = core::mem::take(&mut work.worker_batches8);
				let mut worker_batches4 = core::mem::take(&mut work.worker_batches4);
				let mut worker_bucket_ranges = core::mem::take(&mut work.worker_bucket_ranges);
				let mut tail_contacts = core::mem::take(&mut work.tail_contacts);
				let mut worker_tail_ranges = core::mem::take(&mut work.worker_tail_ranges);
				if worker_batches8.len() < num_workers {
					worker_batches8.resize_with(num_workers, ContactBatch8Pool::default);
				}
				if worker_batches4.is_empty() {
					worker_batches4.resize_with(1, ContactBatch4Pool::default);
				}
				if worker_bucket_ranges.len() < num_workers {
					worker_bucket_ranges.resize_with(num_workers, Vec::new);
				}
				for wb in &mut worker_batches8 {
					wb.clear();
				}
				worker_batches4[0].clear();
				for wr in &mut worker_bucket_ranges {
					wr.clear();
				}
				tail_contacts.clear();
				worker_tail_ranges.clear();
				worker_tail_ranges.reserve(contact_colors.ranges.len());

				for &(start, end) in &contact_colors.ranges {
					let len = end - start;
					let full8 = len / 8;
					let full4 = (len % 8) / 4;
					let tail_start = start + full8 * 8 + full4 * 4;
					let t_start = tail_contacts.len();
					tail_contacts.extend(cached[tail_start..end].iter().cloned());
					worker_tail_ranges.push((t_start, tail_contacts.len()));
				}

				let ranges_ref: &[(usize, usize)] = &contact_colors.ranges;
				let tail_split = ranges_ref
					.iter()
					.rposition(|&(s, e)| e - s >= MIN_COOP_BUCKET_SIZE)
					.map_or(0, |i| i + 1);
				let num_buckets = ranges_ref.len();

				// Check whether we can fuse vel_solve + pose integration + ngs_solve in this single scope.
				let active_fused = fused_ngs.filter(|ctx| {
					ctx.position_iterations > 0
						&& delta_time > 0.0
						&& work.body_sources.iter().all(|&(_, d)| {
							let st = &ctx.states[d];
							st.body_type != BodyType::Kinematic && !st.is_ccd_integrated()
						})
				});

				let barrier = SpinBarrier::new(num_workers);
				let barrier_ref = &barrier;
				let bodies_ref: &[SolverBody] = &work.bodies;
				let cached_ref: &[PrecomputedManifold] = &cached;
				let vels_ref: &[AtomicSolverVel] = &atomic_vels[..work.bodies.len()];
				let tail_ranges_ref: &[(usize, usize)] = &worker_tail_ranges;
				let total_passes = velocity_iterations + 2;

				if let Some(ctx) = active_fused {
					let num_bodies = work.bodies.len();
					let position_iterations = ctx.position_iterations;
					let masses_cold_ref = ctx.masses_cold;
					let sources_ref: &[(baryon_core::BodyHandle, usize)] = &work.body_sources;
					let manifold_store_indices_ref: &[usize] = &work.manifold_store_indices;
					let manifold_indices_ref: &[(usize, usize)] = &work.manifold_indices;

					let mut atomic_poses = core::mem::take(&mut work.atomic_poses);
					if atomic_poses.len() < num_bodies {
						atomic_poses.resize_with(num_bodies, AtomicSolverPose::default);
					}
					let mut atomic_inv_inertias = core::mem::take(&mut work.atomic_inv_inertias);
					if atomic_inv_inertias.len() < num_bodies {
						atomic_inv_inertias.resize_with(num_bodies, AtomicSolverInvInertia::default);
					}
					let mut worker_ngs_batches8 = core::mem::take(&mut work.worker_ngs_batches8);
					let mut worker_ngs_batches4 = core::mem::take(&mut work.worker_ngs_batches4);
					let mut worker_ngs_bucket_ranges = core::mem::take(&mut work.worker_ngs_bucket_ranges);
					let mut tail_ngs_manifolds = core::mem::take(&mut work.tail_ngs_manifolds);
					let mut worker_ngs_tail_ranges = core::mem::take(&mut work.worker_ngs_tail_ranges);
					if worker_ngs_batches8.len() < num_workers {
						worker_ngs_batches8.resize_with(num_workers, Vec::new);
					}
					if worker_ngs_bucket_ranges.len() < num_workers {
						worker_ngs_bucket_ranges.resize_with(num_workers, Vec::new);
					}
					for nb in &mut worker_ngs_batches8[..num_workers] {
						nb.clear();
					}
					worker_ngs_batches4.clear();
					for nr in &mut worker_ngs_bucket_ranges[..num_workers] {
						nr.clear();
					}
					tail_ngs_manifolds.clear();
					worker_ngs_tail_ranges.clear();
					worker_ngs_tail_ranges.reserve(num_buckets);

					let atomic_poses_ref: &[AtomicSolverPose] = &atomic_poses[..num_bodies];
					let atomic_inv_i_ref: &[AtomicSolverInvInertia] = &atomic_inv_inertias[..num_bodies];
					let changed_iter = [AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX)];
					let changed_iter_ref = &changed_iter;

					let (wb0_8, wb_rest_8) = worker_batches8[..num_workers].split_first_mut().unwrap();
					let wb0_4 = &mut worker_batches4[0];
					let (wr0, wr_rest) = worker_bucket_ranges[..num_workers].split_first_mut().unwrap();
					let (nwb0_8, nwb_rest_8) = worker_ngs_batches8[..num_workers].split_first_mut().unwrap();
					let (nwr0, nwr_rest) = worker_ngs_bucket_ranges[..num_workers].split_first_mut().unwrap();
					let dummy_nm = NgsManifold::inactive(0, 0);

					rayon::scope(|s| {
						for (idx_rest, (((wb8, wr), nwb8), nwr)) in wb_rest_8
							.iter_mut()
							.zip(wr_rest.iter_mut())
							.zip(nwb_rest_8.iter_mut())
							.zip(nwr_rest.iter_mut())
							.enumerate()
						{
							let tid = idx_rest + 1;
							s.spawn(move |_| {
								// 1a. Warm-start major buckets cooperatively.
								for &(start, end) in &ranges_ref[..tail_split] {
									let len = end - start;
									let lo = start + (tid * len) / num_workers;
									let hi = start + ((tid + 1) * len) / num_workers;
									for pm in &cached_ref[lo..hi] {
										warm_start_contact_atomic(pm, bodies_ref, vels_ref);
									}
									barrier_ref.wait();
								}

								// 1b. Pack this worker's ContactBatch8 slices directly.
								for &(start, end) in &ranges_ref[..tail_split] {
									let full8 = (end - start) / 8;
									let lo = (tid * full8) / num_workers;
									let hi = ((tid + 1) * full8) / num_workers;
									let b8_start = wb8.batches.len();
									for i in lo..hi {
										let base = start + i * 8;
										let sl = &cached_ref[base..base + 8];
										wb8.push(
											[
												&sl[0], &sl[1], &sl[2], &sl[3], &sl[4], &sl[5], &sl[6], &sl[7],
											],
											bodies_ref,
										);
									}
									wr.push(WorkerBucketRange {
										b8_start,
										b8_end: wb8.batches.len(),
										b4_start: 0,
										b4_end: 0,
									});
								}
								wr.resize(num_buckets, WorkerBucketRange::default());
								if tail_split < num_buckets {
									barrier_ref.wait();
								}

								// 1c. Velocity + relaxation passes.
								for pass in 0..total_passes {
									let use_bias = pass < velocity_iterations;
									for r in &wr[..tail_split] {
										for b in &mut wb8.batches[r.b8_start..r.b8_end] {
											solve_contact_velocity_8wide_atomic(
												b,
												&mut wb8.points,
												&wb8.blocks,
												vels_ref,
												use_bias,
											);
										}
										barrier_ref.wait();
									}
									if tail_split < num_buckets {
										barrier_ref.wait();
									}
								}

								// 2. In-scope velocity cleanup + pose prediction (partitioned by body range).
								let b_lo = (tid * num_bodies) / num_workers;
								let b_hi = ((tid + 1) * num_bodies) / num_workers;
								for i in b_lo..b_hi {
									let sb = &bodies_ref[i];
									if sb.is_dynamic {
										let (lin_raw, ang_raw) = vels_ref[i].load();
										let mut v = SolverVel {
											linear: lin_raw,
											angular: ang_raw,
										};
										apply_body_cleanup(sb, &mut v);
										vels_ref[i].store(v.linear, v.angular);
										let new_pose = Pose {
											position: sb.pose.position + v.linear * delta_time,
											orientation: integrate_quat_delta(
												sb.pose.orientation,
												v.angular * delta_time,
											),
										};
										let new_inv_i = masses_cold_ref[sources_ref[i].1].compute_world_inertia(
											new_pose.orientation,
											BodyType::Dynamic,
											sb.locked_axes,
										);
										atomic_poses_ref[i].store(new_pose);
										atomic_inv_i_ref[i].store(new_inv_i);
									} else {
										atomic_poses_ref[i].store(sb.pose);
										atomic_inv_i_ref[i].store(sb.inv_inertia);
									}
								}
								barrier_ref.wait();

								// 3a. Build & pack this worker's NGS 8-wide batches reusing the exact same bucket partition.
								for &(start, end) in &ranges_ref[..tail_split] {
									let full8 = (end - start) / 8;
									let lo = (tid * full8) / num_workers;
									let hi = ((tid + 1) * full8) / num_workers;
									let b8_start = nwb8.len();
									for i in lo..hi {
										let base = start + i * 8;
										let nms: [NgsManifold; 8] = core::array::from_fn(|k| {
											let m_idx = base + k;
											let si = manifold_store_indices_ref[m_idx];
											let (ia, ib) = manifold_indices_ref[m_idx];
											build_ngs_manifold_atomic(
												&store_manifolds[si],
												ia,
												ib,
												&bodies_ref[ia],
												&bodies_ref[ib],
												atomic_poses_ref,
											)
											.unwrap_or_else(|| NgsManifold::inactive(ia, ib))
										});
										nwb8.push(NgsBatch8::pack_atomic(
											[
												&nms[0], &nms[1], &nms[2], &nms[3], &nms[4], &nms[5], &nms[6], &nms[7],
											],
											atomic_inv_i_ref,
										));
									}
									nwr.push(WorkerBucketRange {
										b8_start,
										b8_end: nwb8.len(),
										b4_start: 0,
										b4_end: 0,
									});
								}
								nwr.resize(num_buckets, WorkerBucketRange::default());
								barrier_ref.wait();

								// 3b. NGS position iterations.
								for iter in 0..position_iterations {
									let slot = iter & 1;
									let mut local_changed = false;
									for (b_idx, r) in nwr[..tail_split].iter().enumerate() {
										for b in &nwb8[r.b8_start..r.b8_end] {
											local_changed |= solve_ngs_batch8_atomic(b, atomic_poses_ref);
										}
										if tail_split == num_buckets && b_idx + 1 == tail_split && local_changed {
											changed_iter_ref[slot].store(iter, Ordering::Relaxed);
										}
										barrier_ref.wait();
									}
									if tail_split < num_buckets {
										if local_changed {
											changed_iter_ref[slot].store(iter, Ordering::Relaxed);
										}
										if iter + 1 < position_iterations {
											barrier_ref.wait();
										}
									}
									if iter + 1 < position_iterations
										&& changed_iter_ref[slot].load(Ordering::Relaxed) != iter
									{
										break;
									}
								}
							});
						}

						// Worker 0.
						// 1a. Warm-start major buckets cooperatively, then tail buckets serially.
						for &(start, end) in &ranges_ref[..tail_split] {
							let len = end - start;
							let hi = start + len / num_workers;
							for pm in &cached_ref[start..hi] {
								warm_start_contact_atomic(pm, bodies_ref, vels_ref);
							}
							barrier_ref.wait();
						}
						for &(start, end) in &ranges_ref[tail_split..] {
							for pm in &cached_ref[start..end] {
								warm_start_contact_atomic(pm, bodies_ref, vels_ref);
							}
						}

						// 1b. Pack worker 0's ContactBatch8 slices + per-bucket ContactBatch4 slice.
						for (b_idx, &(start, end)) in ranges_ref.iter().enumerate() {
							let len = end - start;
							let full8 = len / 8;
							let full4 = (len % 8) / 4;
							let (lo, hi) = if b_idx < tail_split {
								(0, full8 / num_workers)
							} else {
								(0, full8)
							};
							let b8_start = wb0_8.batches.len();
							for i in lo..hi {
								let base = start + i * 8;
								let sl = &cached_ref[base..base + 8];
								wb0_8.push(
									[
										&sl[0], &sl[1], &sl[2], &sl[3], &sl[4], &sl[5], &sl[6], &sl[7],
									],
									bodies_ref,
								);
							}
							let b8_end = wb0_8.batches.len();
							let b4_start = wb0_4.batches.len();
							let base4 = start + full8 * 8;
							for i in 0..full4 {
								let base = base4 + i * 4;
								let sl = &cached_ref[base..base + 4];
								wb0_4.push([&sl[0], &sl[1], &sl[2], &sl[3]], bodies_ref);
							}
							wr0.push(WorkerBucketRange {
								b8_start,
								b8_end,
								b4_start,
								b4_end: wb0_4.batches.len(),
							});
						}
						if tail_split < num_buckets {
							barrier_ref.wait();
						}

						// 1c. Velocity + relaxation passes.
						for pass in 0..total_passes {
							let use_bias = pass < velocity_iterations;
							for b_idx in 0..tail_split {
								let r = wr0[b_idx];
								for b in &mut wb0_8.batches[r.b8_start..r.b8_end] {
									solve_contact_velocity_8wide_atomic(
										b,
										&mut wb0_8.points,
										&wb0_8.blocks,
										vels_ref,
										use_bias,
									);
								}
								for b in &mut wb0_4.batches[r.b4_start..r.b4_end] {
									solve_contact_velocity_4wide_atomic(
										b,
										&mut wb0_4.points,
										&wb0_4.blocks,
										vels_ref,
										use_bias,
									);
								}
								let (t_start, t_end) = tail_ranges_ref[b_idx];
								for pm in &mut tail_contacts[t_start..t_end] {
									solve_contact_velocity_atomic(pm, bodies_ref, vels_ref, use_bias);
								}
								barrier_ref.wait();
							}
							if tail_split < num_buckets {
								for b_idx in tail_split..num_buckets {
									let r = wr0[b_idx];
									for b in &mut wb0_8.batches[r.b8_start..r.b8_end] {
										solve_contact_velocity_8wide_atomic(
											b,
											&mut wb0_8.points,
											&wb0_8.blocks,
											vels_ref,
											use_bias,
										);
									}
									for b in &mut wb0_4.batches[r.b4_start..r.b4_end] {
										solve_contact_velocity_4wide_atomic(
											b,
											&mut wb0_4.points,
											&wb0_4.blocks,
											vels_ref,
											use_bias,
										);
									}
									let (t_start, t_end) = tail_ranges_ref[b_idx];
									for pm in &mut tail_contacts[t_start..t_end] {
										solve_contact_velocity_atomic(pm, bodies_ref, vels_ref, use_bias);
									}
								}
								barrier_ref.wait();
							}
						}

						// 2. Worker 0 in-scope velocity cleanup + pose prediction.
						let b_hi = num_bodies / num_workers;
						for i in 0..b_hi {
							let sb = &bodies_ref[i];
							if sb.is_dynamic {
								let (lin_raw, ang_raw) = vels_ref[i].load();
								let mut v = SolverVel {
									linear: lin_raw,
									angular: ang_raw,
								};
								apply_body_cleanup(sb, &mut v);
								vels_ref[i].store(v.linear, v.angular);
								let new_pose = Pose {
									position: sb.pose.position + v.linear * delta_time,
									orientation: integrate_quat_delta(sb.pose.orientation, v.angular * delta_time),
								};
								let new_inv_i = masses_cold_ref[sources_ref[i].1].compute_world_inertia(
									new_pose.orientation,
									BodyType::Dynamic,
									sb.locked_axes,
								);
								atomic_poses_ref[i].store(new_pose);
								atomic_inv_i_ref[i].store(new_inv_i);
							} else {
								atomic_poses_ref[i].store(sb.pose);
								atomic_inv_i_ref[i].store(sb.inv_inertia);
							}
						}
						barrier_ref.wait();

						// 3a. Worker 0 builds & packs its NGS 8-wide batches + 4-wide batches + tail manifolds.
						for (b_idx, &(start, end)) in ranges_ref.iter().enumerate() {
							let len = end - start;
							let full8 = len / 8;
							let full4 = (len % 8) / 4;
							let (lo, hi) = if b_idx < tail_split {
								(0, full8 / num_workers)
							} else {
								(0, full8)
							};
							let b8_start = nwb0_8.len();
							for i in lo..hi {
								let base = start + i * 8;
								let nms: [NgsManifold; 8] = core::array::from_fn(|k| {
									let m_idx = base + k;
									let si = manifold_store_indices_ref[m_idx];
									let (ia, ib) = manifold_indices_ref[m_idx];
									build_ngs_manifold_atomic(
										&store_manifolds[si],
										ia,
										ib,
										&bodies_ref[ia],
										&bodies_ref[ib],
										atomic_poses_ref,
									)
									.unwrap_or_else(|| NgsManifold::inactive(ia, ib))
								});
								nwb0_8.push(NgsBatch8::pack_atomic(
									[
										&nms[0], &nms[1], &nms[2], &nms[3], &nms[4], &nms[5], &nms[6], &nms[7],
									],
									atomic_inv_i_ref,
								));
							}
							let b8_end = nwb0_8.len();
							let b4_start = worker_ngs_batches4.len();
							let base4 = start + full8 * 8;
							for i in 0..full4 {
								let base = base4 + i * 4;
								let nms: [NgsManifold; 4] = core::array::from_fn(|k| {
									let m_idx = base + k;
									let si = manifold_store_indices_ref[m_idx];
									let (ia, ib) = manifold_indices_ref[m_idx];
									build_ngs_manifold_atomic(
										&store_manifolds[si],
										ia,
										ib,
										&bodies_ref[ia],
										&bodies_ref[ib],
										atomic_poses_ref,
									)
									.unwrap_or_else(|| NgsManifold::inactive(ia, ib))
								});
								worker_ngs_batches4.push(NgsBatch4::pack_atomic(
									[&nms[0], &nms[1], &nms[2], &nms[3]],
									atomic_inv_i_ref,
								));
							}
							let b4_end = worker_ngs_batches4.len();
							nwr0.push(WorkerBucketRange {
								b8_start,
								b8_end,
								b4_start,
								b4_end,
							});
							let tail_start = base4 + full4 * 4;
							let t_start = tail_ngs_manifolds.len();
							for m_idx in tail_start..end {
								let si = manifold_store_indices_ref[m_idx];
								let (ia, ib) = manifold_indices_ref[m_idx];
								let nm = build_ngs_manifold_atomic(
									&store_manifolds[si],
									ia,
									ib,
									&bodies_ref[ia],
									&bodies_ref[ib],
									atomic_poses_ref,
								)
								.unwrap_or(dummy_nm);
								tail_ngs_manifolds.push(nm);
							}
							worker_ngs_tail_ranges.push((t_start, tail_ngs_manifolds.len()));
						}
						barrier_ref.wait();

						// 3b. Worker 0 NGS position iterations.
						for iter in 0..position_iterations {
							let slot = iter & 1;
							let mut local_changed = false;
							for b_idx in 0..tail_split {
								let r = nwr0[b_idx];
								for b in &nwb0_8[r.b8_start..r.b8_end] {
									local_changed |= solve_ngs_batch8_atomic(b, atomic_poses_ref);
								}
								for b in &worker_ngs_batches4[r.b4_start..r.b4_end] {
									local_changed |= solve_ngs_batch4_atomic(b, atomic_poses_ref);
								}
								let (t_start, t_end) = worker_ngs_tail_ranges[b_idx];
								for nm in &tail_ngs_manifolds[t_start..t_end] {
									local_changed |=
										solve_ngs_manifold_atomic_inv_i(nm, atomic_poses_ref, atomic_inv_i_ref);
								}
								if tail_split == num_buckets && b_idx + 1 == tail_split && local_changed {
									changed_iter_ref[slot].store(iter, Ordering::Relaxed);
								}
								barrier_ref.wait();
							}
							if tail_split < num_buckets {
								for b_idx in tail_split..num_buckets {
									let r = nwr0[b_idx];
									for b in &nwb0_8[r.b8_start..r.b8_end] {
										local_changed |= solve_ngs_batch8_atomic(b, atomic_poses_ref);
									}
									for b in &worker_ngs_batches4[r.b4_start..r.b4_end] {
										local_changed |= solve_ngs_batch4_atomic(b, atomic_poses_ref);
									}
									let (t_start, t_end) = worker_ngs_tail_ranges[b_idx];
									for nm in &tail_ngs_manifolds[t_start..t_end] {
										local_changed |=
											solve_ngs_manifold_atomic_inv_i(nm, atomic_poses_ref, atomic_inv_i_ref);
									}
								}
								if local_changed {
									changed_iter_ref[slot].store(iter, Ordering::Relaxed);
								}
								if iter + 1 < position_iterations {
									barrier_ref.wait();
								}
							}
							if iter + 1 < position_iterations
								&& changed_iter_ref[slot].load(Ordering::Relaxed) != iter
							{
								break;
							}
						}
					});

					// Sync poses and world inertias back to work.bodies.
					for ((sb, &(_, d)), ap) in work
						.bodies
						.iter_mut()
						.zip(work.body_sources.iter())
						.zip(atomic_poses[..num_bodies].iter())
					{
						if sb.is_dynamic {
							let pose = ap.load();
							sb.inv_inertia =
								masses_cold_ref[d].compute_world_inertia(pose.orientation, BodyType::Dynamic, sb.locked_axes);
							sb.pose = pose;
						}
					}

					work.atomic_poses = atomic_poses;
					work.atomic_inv_inertias = atomic_inv_inertias;
					work.worker_ngs_batches8 = worker_ngs_batches8;
					work.worker_ngs_batches4 = worker_ngs_batches4;
					work.worker_ngs_bucket_ranges = worker_ngs_bucket_ranges;
					work.tail_ngs_manifolds = tail_ngs_manifolds;
					work.worker_ngs_tail_ranges = worker_ngs_tail_ranges;
					work.fused_vel_and_ngs = true;
					work.ngs_modified = true;
					work.last_ngs_color_buckets = num_buckets;
				} else {
					let (wb0_8, wb_rest_8) = worker_batches8[..num_workers].split_first_mut().unwrap();
					let wb0_4 = &mut worker_batches4[0];
					let (wr0, wr_rest) = worker_bucket_ranges[..num_workers].split_first_mut().unwrap();

					rayon::scope(|s| {
						for (idx_rest, (wb8, wr)) in wb_rest_8.iter_mut().zip(wr_rest.iter_mut()).enumerate() {
							let tid = idx_rest + 1;
							s.spawn(move |_| {
								// 1. Warm-start major buckets cooperatively.
								for &(start, end) in &ranges_ref[..tail_split] {
									let len = end - start;
									let lo = start + (tid * len) / num_workers;
									let hi = start + ((tid + 1) * len) / num_workers;
									for pm in &cached_ref[lo..hi] {
										warm_start_contact_atomic(pm, bodies_ref, vels_ref);
									}
									barrier_ref.wait();
								}

								// 2. Pack this worker's ContactBatch8 slices directly.
								for &(start, end) in &ranges_ref[..tail_split] {
									let full8 = (end - start) / 8;
									let lo = (tid * full8) / num_workers;
									let hi = ((tid + 1) * full8) / num_workers;
									let b8_start = wb8.batches.len();
									for i in lo..hi {
										let base = start + i * 8;
										let sl = &cached_ref[base..base + 8];
										wb8.push(
											[
												&sl[0], &sl[1], &sl[2], &sl[3], &sl[4], &sl[5], &sl[6], &sl[7],
											],
											bodies_ref,
										);
									}
									wr.push(WorkerBucketRange {
										b8_start,
										b8_end: wb8.batches.len(),
										b4_start: 0,
										b4_end: 0,
									});
								}
								wr.resize(num_buckets, WorkerBucketRange::default());
								if tail_split < num_buckets {
									barrier_ref.wait();
								}

								// 3. Velocity + relaxation passes.
								for pass in 0..total_passes {
									let use_bias = pass < velocity_iterations;
									for r in &wr[..tail_split] {
										for b in &mut wb8.batches[r.b8_start..r.b8_end] {
											solve_contact_velocity_8wide_atomic(
												b,
												&mut wb8.points,
												&wb8.blocks,
												vels_ref,
												use_bias,
											);
										}
										barrier_ref.wait();
									}
									if tail_split < num_buckets && pass + 1 < total_passes {
										barrier_ref.wait();
									}
								}
							});
						}

						// Worker 0.
						// 1. Warm-start major buckets cooperatively, then tail buckets serially.
						for &(start, end) in &ranges_ref[..tail_split] {
							let len = end - start;
							let hi = start + len / num_workers;
							for pm in &cached_ref[start..hi] {
								warm_start_contact_atomic(pm, bodies_ref, vels_ref);
							}
							barrier_ref.wait();
						}
						for &(start, end) in &ranges_ref[tail_split..] {
							for pm in &cached_ref[start..end] {
								warm_start_contact_atomic(pm, bodies_ref, vels_ref);
							}
						}

						// 2. Pack worker 0's ContactBatch8 slices + per-bucket ContactBatch4 slice.
						for (b_idx, &(start, end)) in ranges_ref.iter().enumerate() {
							let len = end - start;
							let full8 = len / 8;
							let full4 = (len % 8) / 4;
							let (lo, hi) = if b_idx < tail_split {
								(0, full8 / num_workers)
							} else {
								(0, full8)
							};
							let b8_start = wb0_8.batches.len();
							for i in lo..hi {
								let base = start + i * 8;
								let sl = &cached_ref[base..base + 8];
								wb0_8.push(
									[
										&sl[0], &sl[1], &sl[2], &sl[3], &sl[4], &sl[5], &sl[6], &sl[7],
									],
									bodies_ref,
								);
							}
							let b8_end = wb0_8.batches.len();
							let b4_start = wb0_4.batches.len();
							let base4 = start + full8 * 8;
							for i in 0..full4 {
								let base = base4 + i * 4;
								let sl = &cached_ref[base..base + 4];
								wb0_4.push([&sl[0], &sl[1], &sl[2], &sl[3]], bodies_ref);
							}
							wr0.push(WorkerBucketRange {
								b8_start,
								b8_end,
								b4_start,
								b4_end: wb0_4.batches.len(),
							});
						}
						if tail_split < num_buckets {
							barrier_ref.wait();
						}

						// 3. Velocity + relaxation passes.
						for pass in 0..total_passes {
							let use_bias = pass < velocity_iterations;
							for b_idx in 0..tail_split {
								let r = wr0[b_idx];
								for b in &mut wb0_8.batches[r.b8_start..r.b8_end] {
									solve_contact_velocity_8wide_atomic(
										b,
										&mut wb0_8.points,
										&wb0_8.blocks,
										vels_ref,
										use_bias,
									);
								}
								for b in &mut wb0_4.batches[r.b4_start..r.b4_end] {
									solve_contact_velocity_4wide_atomic(
										b,
										&mut wb0_4.points,
										&wb0_4.blocks,
										vels_ref,
										use_bias,
									);
								}
								let (t_start, t_end) = tail_ranges_ref[b_idx];
								for pm in &mut tail_contacts[t_start..t_end] {
									solve_contact_velocity_atomic(pm, bodies_ref, vels_ref, use_bias);
								}
								barrier_ref.wait();
							}
							if tail_split < num_buckets {
								for b_idx in tail_split..num_buckets {
									let r = wr0[b_idx];
									for b in &mut wb0_8.batches[r.b8_start..r.b8_end] {
										solve_contact_velocity_8wide_atomic(
											b,
											&mut wb0_8.points,
											&wb0_8.blocks,
											vels_ref,
											use_bias,
										);
									}
									for b in &mut wb0_4.batches[r.b4_start..r.b4_end] {
										solve_contact_velocity_4wide_atomic(
											b,
											&mut wb0_4.points,
											&wb0_4.blocks,
											vels_ref,
											use_bias,
										);
									}
									let (t_start, t_end) = tail_ranges_ref[b_idx];
									for pm in &mut tail_contacts[t_start..t_end] {
										solve_contact_velocity_atomic(pm, bodies_ref, vels_ref, use_bias);
									}
								}
								if pass + 1 < total_passes {
									barrier_ref.wait();
								}
							}
						}
					});
				}

				ran_coop = true;
				work.worker_batches8 = worker_batches8;
				work.worker_batches4 = worker_batches4;
				work.worker_bucket_ranges = worker_bucket_ranges;
				work.tail_contacts = tail_contacts;
				work.worker_tail_ranges = worker_tail_ranges;
			}
		}
		#[cfg(feature = "parallel")]
		let run_fallback = !ran_coop;
		#[cfg(not(feature = "parallel"))]
		let run_fallback = true;
		if run_fallback {
			for _ in 0..velocity_iterations {
				solve_contact_buckets(
					&mut cached,
					has_contact_colors.then_some(&contact_colors),
					&mut batches8,
					&mut batches4,
					&bucket_batch_ranges,
					&work.bodies,
					&mut work.vels,
					&mut atomic_vels,
					&mut vels_in_atomic,
					true,
					thread_count,
				);
			}
			for _ in 0..2 {
				solve_contact_buckets(
					&mut cached,
					has_contact_colors.then_some(&contact_colors),
					&mut batches8,
					&mut batches4,
					&bucket_batch_ranges,
					&work.bodies,
					&mut work.vels,
					&mut atomic_vels,
					&mut vels_in_atomic,
					false,
					thread_count,
				);
			}
		}
	}

	#[cfg(feature = "parallel")]
	ensure_solver_vels(&mut vels_in_atomic, &work.bodies, &mut atomic_vels, &mut work.vels);
	work.cached_contacts = cached;
	work.batches8 = batches8;
	work.batches4 = batches4;
	work.bucket_batch_ranges = bucket_batch_ranges;
	#[cfg(feature = "parallel")]
	{
		work.atomic_vels = atomic_vels;
	}
	work.contact_colors = contact_colors;
	work.has_contact_colors = has_contact_colors;
	work.coloring_scratch = coloring_scratch;
	work.active_contact_count = active_count;

	if !work.fused_vel_and_ngs {
		for (sb, v) in work.bodies.iter().zip(work.vels.iter_mut()) {
			apply_body_cleanup(sb, v);
		}
	}
}

#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn solve_contact_buckets_parallel(
	num_workers: usize,
	wb8_all: &mut [ContactBatch8Pool],
	wb4: &mut ContactBatch4Pool,
	wr_all: &[Vec<WorkerBucketRange>],
	tail_contacts: &mut [PrecomputedManifold],
	tail_ranges: &[(usize, usize)],
	bodies: &[SolverBody],
	vels_ref: &[AtomicSolverVel],
	use_bias: bool,
) {
	let num_buckets = tail_ranges.len();
	let (wb0_8, wb_rest_8) = wb8_all[..num_workers].split_first_mut().unwrap();
	let (wr0, wr_rest) = wr_all[..num_workers].split_first().unwrap();
	let barrier = SpinBarrier::new(num_workers);
	let barrier_ref = &barrier;

	rayon::scope(|s| {
		for (wb8, wr) in wb_rest_8.iter_mut().zip(wr_rest.iter()) {
			s.spawn(move |_| {
				for r in &wr[..num_buckets] {
					for b in &mut wb8.batches[r.b8_start..r.b8_end] {
						solve_contact_velocity_8wide_atomic(b, &mut wb8.points, &wb8.blocks, vels_ref, use_bias);
					}
					barrier_ref.wait();
				}
			});
		}

		for (b_idx, r) in wr0[..num_buckets].iter().enumerate() {
			for b in &mut wb0_8.batches[r.b8_start..r.b8_end] {
				solve_contact_velocity_8wide_atomic(b, &mut wb0_8.points, &wb0_8.blocks, vels_ref, use_bias);
			}
			for b in &mut wb4.batches[r.b4_start..r.b4_end] {
				solve_contact_velocity_4wide_atomic(b, &mut wb4.points, &wb4.blocks, vels_ref, use_bias);
			}
			let (t_start, t_end) = tail_ranges[b_idx];
			for pm in &mut tail_contacts[t_start..t_end] {
				solve_contact_velocity_atomic(pm, bodies, vels_ref, use_bias);
			}
			barrier_ref.wait();
		}
	});
}

#[cfg(feature = "parallel")]
type ContactBucketScratch = AtomicSolverVel;
#[cfg(not(feature = "parallel"))]
type ContactBucketScratch = ();

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "parallel"), allow(unused_variables, unused_mut))]
fn solve_contact_buckets(
	cached: &mut [PrecomputedManifold],
	contact_colors: Option<&ColorBuckets>,
	batches8: &mut ContactBatch8Pool,
	batches4: &mut ContactBatch4Pool,
	bucket_batch_ranges: &[BucketBatchRange],
	bodies: &[SolverBody],
	vels: &mut [SolverVel],
	atomic_vels: &mut [ContactBucketScratch],
	vels_in_atomic: &mut bool,
	use_bias: bool,
	_thread_count: usize,
) {
	#[cfg(feature = "parallel")]
	ensure_solver_vels(vels_in_atomic, bodies, atomic_vels, vels);
	if contact_colors.is_some() {
		for r in bucket_batch_ranges {
			for b in &mut batches8.batches[r.b8_start..r.b8_end] {
				solve_contact_velocity_8wide(b, &mut batches8.points, &batches8.blocks, vels, use_bias);
			}
			for b in &mut batches4.batches[r.b4_start..r.b4_end] {
				solve_contact_velocity_4wide(b, &mut batches4.points, &batches4.blocks, vels, use_bias);
			}
			for pm in &mut cached[r.tail_start..r.tail_end] {
				solve_contact_velocity(pm, bodies, vels, use_bias);
			}
		}
	} else {
		for pm in cached {
			solve_contact_velocity(pm, bodies, vels, use_bias);
		}
	}
}
