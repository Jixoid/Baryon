// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{PrecomputedJoint, PrecomputedJointKind};
use crate::joint::{Joint, JointKind};
use crate::solver::types::{SolverBody, SolverVel};
use baryon_math::{F32x4, Mask32x4, SymMat3, Vec3, Vec3x4};

/// 4-wide SoA representation of a symmetric 3x3 matrix for safe `portable_simd` solves.
#[derive(Debug, Clone, Copy)]
struct SymMat3x4 {
	xx: F32x4,
	yy: F32x4,
	zz: F32x4,
	xy: F32x4,
	xz: F32x4,
	yz: F32x4,
}

impl SymMat3x4 {
	#[inline]
	fn from_mats(mats: [SymMat3; 4]) -> Self {
		Self {
			xx: F32x4::from_array(mats.map(|m| m.xx)),
			yy: F32x4::from_array(mats.map(|m| m.yy)),
			zz: F32x4::from_array(mats.map(|m| m.zz)),
			xy: F32x4::from_array(mats.map(|m| m.xy)),
			xz: F32x4::from_array(mats.map(|m| m.xz)),
			yz: F32x4::from_array(mats.map(|m| m.yz)),
		}
	}

	#[inline]
	fn mul_vec3(&self, v: Vec3x4) -> Vec3x4 {
		Vec3x4 {
			x: self.xx * v.x + self.xy * v.y + self.xz * v.z,
			y: self.xy * v.x + self.yy * v.y + self.yz * v.z,
			z: self.xz * v.x + self.yz * v.y + self.zz * v.z,
		}
	}
}

/// 4-wide SoA representation of a general 3x3 matrix (used for `PrecomputedSym3::inv_k`).
#[derive(Debug, Clone, Copy)]
struct Mat3x4 {
	c0: Vec3x4,
	c1: Vec3x4,
	c2: Vec3x4,
}

impl Mat3x4 {
	#[inline]
	fn from_cols(c0: [Vec3; 4], c1: [Vec3; 4], c2: [Vec3; 4]) -> Self {
		Self {
			c0: Vec3x4::from_vecs(c0),
			c1: Vec3x4::from_vecs(c1),
			c2: Vec3x4::from_vecs(c2),
		}
	}

	#[inline]
	fn mul_vec3(&self, v: Vec3x4) -> Vec3x4 {
		self.c0 * v.x + self.c1 * v.y + self.c2 * v.z
	}
}

/// 4-wide SoA SIMD batch for `ConeTwist` velocity constraints (point-to-point 3D solve + swing + twist limits).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConeTwistBatch4 {
	idx_a: [usize; 4],
	idx_b: [usize; 4],
	orig_j_idx: [usize; 4],
	dyn_a_bits: u8,
	dyn_b_bits: u8,
	dyn_a_mask: Mask32x4,
	dyn_b_mask: Mask32x4,
	inv_mass_a: Vec3x4,
	inv_mass_b: Vec3x4,
	inv_i_a: SymMat3x4,
	inv_i_b: SymMat3x4,
	r_a: Vec3x4,
	r_b: Vec3x4,
	inv_k_lin: Mat3x4,
	acc_lin: Vec3x4,
	// Swing limit
	swing_active: Mask32x4,
	swing_axis: Vec3x4,
	inv_ang_swing_recip: F32x4,
	acc_swing: F32x4,
	// Twist limit
	twist_active_bits: u8,
	twist_axis: Vec3x4,
	inv_ang_twist_recip: F32x4,
	twist_mode: [u8; 4], // 0 = locked, 1 = lower, 2 = upper
	acc_twist: F32x4,
}

impl ConeTwistBatch4 {
	#[inline]
	pub(crate) fn solve_velocity(&mut self, vels: &mut [SolverVel]) {
		let mut va = Vec3x4::from_vecs(self.idx_a.map(|i| vels[i].linear));
		let mut wa = Vec3x4::from_vecs(self.idx_a.map(|i| vels[i].angular));
		let mut vb = Vec3x4::from_vecs(self.idx_b.map(|i| vels[i].linear));
		let mut wb = Vec3x4::from_vecs(self.idx_b.map(|i| vels[i].angular));

		// 1. 3D point-to-point linear solve.
		let va_p = va + wa.cross(self.r_a);
		let vb_p = vb + wb.cross(self.r_b);
		let rhs = -(va_p - vb_p);
		let imp = self.inv_k_lin.mul_vec3(rhs);
		self.acc_lin += imp;

		let lin_da = Vec3x4::new(
			imp.x * self.inv_mass_a.x,
			imp.y * self.inv_mass_a.y,
			imp.z * self.inv_mass_a.z,
		);
		let ang_da = self.inv_i_a.mul_vec3(self.r_a.cross(imp));
		va = Vec3x4::select_mask(self.dyn_a_mask, va + lin_da, va);
		wa = Vec3x4::select_mask(self.dyn_a_mask, wa + ang_da, wa);

		let neg_imp = -imp;
		let lin_db = Vec3x4::new(
			neg_imp.x * self.inv_mass_b.x,
			neg_imp.y * self.inv_mass_b.y,
			neg_imp.z * self.inv_mass_b.z,
		);
		let ang_db = self.inv_i_b.mul_vec3(-(self.r_b.cross(imp)));
		vb = Vec3x4::select_mask(self.dyn_b_mask, vb + lin_db, vb);
		wb = Vec3x4::select_mask(self.dyn_b_mask, wb + ang_db, wb);

		// 2. Swing limit (1D angular inequality <= 0).
		if self.swing_active.any() {
			let cur_vel = (wb - wa).dot(self.swing_axis);
			let j = -cur_vel * self.inv_ang_swing_recip;
			let old_imp = self.acc_swing;
			let new_imp = F32x4::select_mask(self.swing_active, (old_imp + j).min(F32x4::ZERO), old_imp);
			let delta = F32x4::select_mask(self.swing_active, new_imp - old_imp, F32x4::ZERO);
			self.acc_swing = new_imp;
			let imp_s = self.swing_axis * delta;
			wb = Vec3x4::select_mask(self.dyn_b_mask, wb + self.inv_i_b.mul_vec3(imp_s), wb);
			wa = Vec3x4::select_mask(self.dyn_a_mask, wa + self.inv_i_a.mul_vec3(-imp_s), wa);
		}

		// 3. Twist limit (1D angular equality or inequality).
		if self.twist_active_bits != 0 {
			let cur_vel = (wb - wa).dot(self.twist_axis);
			let j = -cur_vel * self.inv_ang_twist_recip;
			let old_arr = self.acc_twist.to_array();
			let j_arr = j.to_array();
			let mut new_arr = old_arr;
			let mut delta_arr = [0.0_f32; 4];
			for k in 0..4 {
				if (self.twist_active_bits & (1 << k)) != 0 {
					let cand = old_arr[k] + j_arr[k];
					let clamped = match self.twist_mode[k] {
						0 => cand,
						1 => cand.max(0.0),
						_ => cand.min(0.0),
					};
					new_arr[k] = clamped;
					delta_arr[k] = clamped - old_arr[k];
				}
			}
			self.acc_twist = F32x4::from_array(new_arr);
			let imp_t = self.twist_axis * F32x4::from_array(delta_arr);
			wb = Vec3x4::select_mask(self.dyn_b_mask, wb + self.inv_i_b.mul_vec3(imp_t), wb);
			wa = Vec3x4::select_mask(self.dyn_a_mask, wa + self.inv_i_a.mul_vec3(-imp_t), wa);
		}

		// Scatter back (all 4 lanes are from one conflict-free color bucket).
		let va_arr = va.to_vecs();
		let wa_arr = wa.to_vecs();
		let vb_arr = vb.to_vecs();
		let wb_arr = wb.to_vecs();
		for k in 0..4 {
			if (self.dyn_a_bits & (1 << k)) != 0 {
				let ia = self.idx_a[k];
				vels[ia].linear = va_arr[k];
				vels[ia].angular = wa_arr[k];
			}
			if (self.dyn_b_bits & (1 << k)) != 0 {
				let ib = self.idx_b[k];
				vels[ib].linear = vb_arr[k];
				vels[ib].angular = wb_arr[k];
			}
		}
	}

	#[inline]
	pub(crate) fn writeback(&self, joints: &mut [(baryon_core::JointHandle, Joint)]) {
		let lin_arr = self.acc_lin.to_vecs();
		let swing_arr = self.acc_swing.to_array();
		let twist_arr = self.acc_twist.to_array();
		for k in 0..4 {
			if let JointKind::ConeTwist {
				acc_impulse_linear,
				acc_swing_impulse,
				acc_twist_impulse,
				..
			} = &mut joints[self.orig_j_idx[k]].1.kind
			{
				*acc_impulse_linear = lin_arr[k];
				*acc_swing_impulse = swing_arr[k];
				*acc_twist_impulse = twist_arr[k];
			}
		}
	}
}

/// Reusable pool of 4-wide SoA `ConeTwist` batches packed from deterministic color buckets.
#[derive(Debug, Default)]
pub(crate) struct ConeTwistBatch4Pool {
	pub(crate) batches: Vec<ConeTwistBatch4>,
}

impl ConeTwistBatch4Pool {
	pub(crate) fn clear(&mut self) {
		self.batches.clear();
	}

	pub(crate) fn push_4(
		&mut self,
		orig_j_idx: [usize; 4],
		joints: &[(baryon_core::JointHandle, Joint)],
		joint_indices: &[(usize, usize)],
		pre_joints: &[PrecomputedJoint],
		bodies: &[SolverBody],
	) -> bool {
		let mut idx_a = [0usize; 4];
		let mut idx_b = [0usize; 4];
		let mut dyn_a_bits = 0u8;
		let mut dyn_b_bits = 0u8;
		let mut dyn_a_bools = [false; 4];
		let mut dyn_b_bools = [false; 4];
		let mut inv_mass_a = [Vec3::ZERO; 4];
		let mut inv_mass_b = [Vec3::ZERO; 4];
		let mut inv_i_a = [SymMat3::ZERO; 4];
		let mut inv_i_b = [SymMat3::ZERO; 4];
		let mut r_a = [Vec3::ZERO; 4];
		let mut r_b = [Vec3::ZERO; 4];
		let mut c0 = [Vec3::ZERO; 4];
		let mut c1 = [Vec3::ZERO; 4];
		let mut c2 = [Vec3::ZERO; 4];
		let mut acc_lin = [Vec3::ZERO; 4];
		let mut swing_active = [false; 4];
		let mut swing_axis = [Vec3::ZERO; 4];
		let mut inv_ang_swing_recip = [0.0_f32; 4];
		let mut acc_swing = [0.0_f32; 4];
		let mut twist_active_bits = 0u8;
		let mut twist_axis = [Vec3::ZERO; 4];
		let mut inv_ang_twist_recip = [0.0_f32; 4];
		let mut twist_mode = [0u8; 4];
		let mut acc_twist = [0.0_f32; 4];

		for k in 0..4 {
			let j_idx = orig_j_idx[k];
			let (ia, ib) = joint_indices[j_idx];
			let pre = &pre_joints[j_idx];
			let (
				JointKind::ConeTwist {
					enable_swing_limit,
					enable_twist_limit,
					lower_twist_limit,
					upper_twist_limit,
					acc_impulse_linear,
					acc_swing_impulse,
					acc_twist_impulse,
					..
				},
				PrecomputedJointKind::ConeTwist {
					k_lin,
					swing_axis: sa_opt,
					inv_ang_swing,
					u_avg,
					twist_angle,
					inv_ang_twist,
					twist_valid,
					twist_is_locked,
				},
			) = (&joints[j_idx].1.kind, pre.kind)
			else {
				return false;
			};
			if !k_lin.has_inv {
				return false;
			}
			// If swing limit is enabled with no swing axis, scalar path zeroes acc_swing_impulse.
			if *enable_swing_limit && sa_opt.is_none() {
				return false;
			}
			let ba = &bodies[ia];
			let bb = &bodies[ib];
			idx_a[k] = ia;
			idx_b[k] = ib;
			if ba.is_dynamic {
				dyn_a_bits |= 1 << k;
				dyn_a_bools[k] = true;
			}
			if bb.is_dynamic {
				dyn_b_bits |= 1 << k;
				dyn_b_bools[k] = true;
			}
			inv_mass_a[k] = ba.inv_mass_vec;
			inv_mass_b[k] = bb.inv_mass_vec;
			inv_i_a[k] = ba.inv_inertia;
			inv_i_b[k] = bb.inv_inertia;
			r_a[k] = pre.r_a;
			r_b[k] = pre.r_b;
			let inv_m = k_lin.inv_k_mat();
			c0[k] = inv_m.x_axis;
			c1[k] = inv_m.y_axis;
			c2[k] = inv_m.z_axis;
			acc_lin[k] = *acc_impulse_linear;

			if *enable_swing_limit
				&& let Some(sa) = sa_opt
				&& inv_ang_swing > 1e-12
			{
				swing_active[k] = true;
				swing_axis[k] = sa;
				inv_ang_swing_recip[k] = inv_ang_swing.recip();
			}
			acc_swing[k] = *acc_swing_impulse;

			if *enable_twist_limit
				&& twist_valid
				&& let Some(ua) = u_avg
				&& (twist_is_locked || twist_angle <= *lower_twist_limit || twist_angle >= *upper_twist_limit)
				&& inv_ang_twist > 1e-12
			{
				twist_active_bits |= 1 << k;
				twist_axis[k] = ua;
				inv_ang_twist_recip[k] = inv_ang_twist.recip();
				twist_mode[k] = if twist_is_locked {
					0
				} else if twist_angle <= *lower_twist_limit {
					1
				} else {
					2
				};
			}
			acc_twist[k] = *acc_twist_impulse;
		}

		self.batches.push(ConeTwistBatch4 {
			idx_a,
			idx_b,
			orig_j_idx,
			dyn_a_bits,
			dyn_b_bits,
			dyn_a_mask: Mask32x4::from_bools(dyn_a_bools),
			dyn_b_mask: Mask32x4::from_bools(dyn_b_bools),
			inv_mass_a: Vec3x4::from_vecs(inv_mass_a),
			inv_mass_b: Vec3x4::from_vecs(inv_mass_b),
			inv_i_a: SymMat3x4::from_mats(inv_i_a),
			inv_i_b: SymMat3x4::from_mats(inv_i_b),
			r_a: Vec3x4::from_vecs(r_a),
			r_b: Vec3x4::from_vecs(r_b),
			inv_k_lin: Mat3x4::from_cols(c0, c1, c2),
			acc_lin: Vec3x4::from_vecs(acc_lin),
			swing_active: Mask32x4::from_bools(swing_active),
			swing_axis: Vec3x4::from_vecs(swing_axis),
			inv_ang_swing_recip: F32x4::from_array(inv_ang_swing_recip),
			acc_swing: F32x4::from_array(acc_swing),
			twist_active_bits,
			twist_axis: Vec3x4::from_vecs(twist_axis),
			inv_ang_twist_recip: F32x4::from_array(inv_ang_twist_recip),
			twist_mode,
			acc_twist: F32x4::from_array(acc_twist),
		});
		true
	}

	#[inline]
	pub(crate) fn solve_range(&mut self, range: core::ops::Range<usize>, vels: &mut [SolverVel]) {
		for b in &mut self.batches[range] {
			b.solve_velocity(vels);
		}
	}

	#[inline]
	pub(crate) fn writeback_all(&self, joints: &mut [(baryon_core::JointHandle, Joint)]) {
		for b in &self.batches {
			b.writeback(joints);
		}
	}
}
