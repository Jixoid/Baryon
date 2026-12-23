// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Engine-agnostic physics backend trait and safe wrapper around `observer_plugin_loader`.
//! Matches `observer/plugin_abi.h` (`OBSERVER_PLUGIN_ABI_VERSION == 1`).

use crate::renderer::RenderBody;
use crate::scenes::{KccRig, SceneKind, load_scene_full};
use baryon::math::{Aabb, Pose, Quat, Vec3};
use baryon::{BodyType, PhysicsWorld, RaycastVehicle, Shape, StepProfile};
use observer_plugin_loader::{LoadedPlugin, PluginBodyState, PluginStepProfile};
use std::path::{Path, PathBuf};

fn body_state_to_render(b: PluginBodyState) -> RenderBody {
	let pos = Vec3::new(b.pos[0], b.pos[1], b.pos[2]);
	let rot = Quat::from_xyzw(b.rot[0], b.rot[1], b.rot[2], b.rot[3]).normalize();
	let pose = Pose::new(pos, rot);
	let shape = match b.shape_kind {
		1 => Shape::Sphere {
			radius: b.half_ext[0].max(0.01),
		},
		2 => Shape::Capsule {
			radius: b.half_ext[0].max(0.01),
			height: b.half_ext[1].max(0.01),
		},
		_ => Shape::Box {
			half_extents: Vec3::new(
				b.half_ext[0].max(0.01),
				b.half_ext[1].max(0.01),
				b.half_ext[2].max(0.01),
			),
		},
	};
	let body_type = match b.body_type {
		0 => BodyType::Static,
		1 => BodyType::Kinematic,
		_ => BodyType::Dynamic,
	};
	let approx_r = b.half_ext[0].max(b.half_ext[1]).max(b.half_ext[2]).max(0.05);
	RenderBody {
		pose,
		shape,
		body_type,
		is_sleeping: b.is_sleeping != 0,
		is_trigger: false,
		linear_velocity: Vec3::new(b.lin_vel[0], b.lin_vel[1], b.lin_vel[2]),
		world_aabb: Aabb::new(pos - Vec3::splat(approx_r), pos + Vec3::splat(approx_r)),
		sliced_mesh: None,
	}
}

fn step_profile_from_plugin(p: PluginStepProfile) -> StepProfile {
	StepProfile {
		total_ms: p.total_ms,
		integrator_ms: p.integrator_ms,
		ccd_ms: p.ccd_ms,
		broadphase_ms: p.broadphase_ms,
		narrowphase_ms: p.narrowphase_ms,
		island_ms: p.island_ms,
		solver_ms: p.solver_ms,
		island_count: p.island_count as usize,
		manifold_count: p.manifold_count as usize,
		contact_count: p.contact_count as usize,
		broadphase_pair_count: p.broadphase_pair_count as usize,
	}
}

/// Engine-agnostic simulation backend interface for Observer.
pub trait PhysicsBackend: Send {
	/// Human-readable engine name (displayed dynamically in the UI).
	fn name(&self) -> &str;
	/// Resets the world and loads the requested scene.
	fn load_scene(&mut self, scene: SceneKind);
	/// Advances the simulation by a single fixed timestep and returns profiling timings.
	fn step(&mut self, fixed_dt: f32) -> StepProfile;
	/// Extracts world-space body states for rendering and multi-engine comparison.
	fn extract_bodies(&self) -> Vec<RenderBody>;
}

/// Built-in Baryon backend wrapping `PhysicsWorld`.
pub struct BaryonBackend {
	world: PhysicsWorld,
}

impl Default for BaryonBackend {
	fn default() -> Self {
		Self::new()
	}
}

impl BaryonBackend {
	#[must_use]
	pub fn new() -> Self {
		Self {
			world: PhysicsWorld::new(),
		}
	}

	#[inline]
	#[must_use]
	pub const fn world(&self) -> &PhysicsWorld {
		&self.world
	}

	#[inline]
	pub const fn world_mut(&mut self) -> &mut PhysicsWorld {
		&mut self.world
	}

	/// Loads a full Baryon scene including optional vehicle and character controller rigs.
	pub fn load_scene_full(&mut self, scene: SceneKind) -> (Option<RaycastVehicle>, Option<KccRig>) {
		load_scene_full(&mut self.world, scene)
	}
}

impl PhysicsBackend for BaryonBackend {
	fn name(&self) -> &str {
		"Baryon"
	}

	fn load_scene(&mut self, scene: SceneKind) {
		let _ = load_scene_full(&mut self.world, scene);
	}

	fn step(&mut self, fixed_dt: f32) -> StepProfile {
		self.world.step(fixed_dt);
		*self.world.last_step_profile()
	}

	fn extract_bodies(&self) -> Vec<RenderBody> {
		let mut out = Vec::with_capacity(self.world.body_count());
		for view in self.world.iter_bodies() {
			out.push(RenderBody {
				pose: *view.pose,
				shape: view.collider.shape.clone(),
				body_type: view.body_type(),
				is_sleeping: view.is_sleeping(),
				is_trigger: view.collider.is_trigger,
				linear_velocity: view.motion.linear_velocity,
				world_aabb: view.world_aabb(),
				sliced_mesh: None,
			});
		}
		out
	}
}

/// Safe `PhysicsBackend` adapter backed by a dynamically loaded `.dll`/`.so` plugin.
pub struct DynamicPluginBackend {
	inner: LoadedPlugin,
}

impl DynamicPluginBackend {
	pub fn load(path: &Path) -> Result<Self, String> {
		let inner = LoadedPlugin::load(path)?;
		Ok(Self { inner })
	}
}

impl PhysicsBackend for DynamicPluginBackend {
	fn name(&self) -> &str {
		self.inner.name()
	}

	fn load_scene(&mut self, scene: SceneKind) {
		let idx = SceneKind::ALL
			.iter()
			.position(|&s| s == scene)
			.unwrap_or(0) as u32;
		let _ = self.inner.load_scene(idx);
	}

	fn step(&mut self, fixed_dt: f32) -> StepProfile {
		step_profile_from_plugin(self.inner.step(fixed_dt))
	}

	fn extract_bodies(&self) -> Vec<RenderBody> {
		self.inner
			.get_bodies()
			.into_iter()
			.map(body_state_to_render)
			.collect()
	}
}

/// Scans `dir` for dynamic plugin libraries (`.dll` on Windows, `.so`/`.dylib` on Unix).
#[must_use]
pub fn discover_plugin_paths(dir: &Path) -> Vec<PathBuf> {
	let Ok(entries) = std::fs::read_dir(dir) else {
		return Vec::new();
	};
	let mut paths = Vec::new();
	for entry in entries.flatten() {
		let path = entry.path();
		if is_supported_library(&path) {
			paths.push(path);
		}
	}
	paths.sort();
	paths
}

#[must_use]
pub fn is_supported_library(path: &Path) -> bool {
	let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
		return false;
	};
	ext.eq_ignore_ascii_case("dll") || ext.eq_ignore_ascii_case("so") || ext.eq_ignore_ascii_case("dylib")
}
