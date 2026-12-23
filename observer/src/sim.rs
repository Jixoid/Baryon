// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::backend::{BaryonBackend, DynamicPluginBackend, PhysicsBackend, discover_plugin_paths};
use crate::render_worker::RenderSignal;
use crate::renderer::{RenderFrameData, SlicedMeshMap};
use crate::scenes::{KccRig, SceneKind, step_scene_kinematics};
use baryon::math::{Aabb, Plane, Pose, Quat, Vec3};
use baryon::{
	BodyDesc, BodyHandle, BodyType, BuoyancyFluid, CollisionEvent, ExplosionDesc, FieldRegion, ForceFalloff,
	FractureOptions, GravityZoneDesc, PhysicsWorld, RadialForceFieldDesc, RaycastVehicle, Shape, SimulationSettings,
	SliceOptions, StepProfile, VehicleControl, VoronoiPattern, WheelCastMode, WindFieldDesc, WorldSnapshot,
};
use nimbus::ui::ToastKind;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct CommandSender {
	tx: Sender<PhysicsCommand>,
}

impl CommandSender {
	#[must_use]
	pub const fn new(tx: Sender<PhysicsCommand>) -> Self {
		Self { tx }
	}

	pub fn send(&self, cmd: PhysicsCommand) {
		let _ = self.tx.send(cmd);
	}
}

const REWIND_CAPACITY: usize = 300;
const REWIND_MAX_BODIES: usize = 250;

struct RewindEntry {
	step: u64,
	snapshot: WorldSnapshot,
	sliced_meshes: SlicedMeshMap,
}

struct RewindBuffer {
	entries: VecDeque<RewindEntry>,
	cursor: usize,
	capacity: usize,
}

impl RewindBuffer {
	fn new(capacity: usize) -> Self {
		Self {
			entries: VecDeque::with_capacity(capacity),
			cursor: 0,
			capacity,
		}
	}

	fn clear(&mut self) {
		self.entries.clear();
		self.cursor = 0;
	}

	fn push(&mut self, world: &PhysicsWorld, step: u64, sliced_meshes: &SlicedMeshMap) {
		if world.body_count() > REWIND_MAX_BODIES {
			return;
		}
		// Truncate any future branch when stepping forward after scrubbing back.
		if !self.entries.is_empty() && self.cursor + 1 < self.entries.len() {
			self.entries.truncate(self.cursor + 1);
		}
		if self.entries.len() >= self.capacity {
			self.entries.pop_front();
		}
		self.entries.push_back(RewindEntry {
			step,
			snapshot: world.save_snapshot(),
			sliced_meshes: sliced_meshes.clone(),
		});
		self.cursor = self.entries.len().saturating_sub(1);
	}

	fn len(&self) -> usize {
		self.entries.len()
	}

	fn cursor(&self) -> usize {
		self.cursor
	}

	fn seek(&mut self, idx: usize) -> Option<&RewindEntry> {
		if self.entries.is_empty() {
			return None;
		}
		let clamped = idx.min(self.entries.len() - 1);
		self.cursor = clamped;
		self.entries.get(clamped)
	}

	fn step_back(&mut self) -> Option<&RewindEntry> {
		if self.entries.is_empty() || self.cursor == 0 {
			return None;
		}
		self.cursor -= 1;
		self.entries.get(self.cursor)
	}
}

pub enum PhysicsCommand {
	TogglePause,
	SingleStep,
	StepBack,
	ScrubToIndex(usize),
	ResetScene,
	SelectScene(SceneKind),
	LoadPlugin(PathBuf),
	UnloadPlugin,
	SetViewMode(i32),
	SaveSnapshot,
	LoadSnapshot,
	DropBox,
	DropSphere,
	SliceBodies,
	FractureBodies,
	FireBullet,
	SetBulletSpeed(f32),
	SetSimSpeed(f32),
	SetSleeping(bool),
	SetSpeculative(bool),
	SetGyro(bool),
	SetVelIters(usize),
	SetThreads(usize),
	SetVehicleAutopilot(bool),
	SetVehicleThrottle(f32),
	SetVehicleSteer(f32),
	SetVehicleBrake(bool),
	SetVehicleHandbrake(bool),
	SetVehicleCastMode(WheelCastMode),
	Shutdown,
}

pub enum UiNotice {
	SyncSettings {
		settings: SimulationSettings,
		scene: SceneKind,
	},
	PauseChanged(bool),
	PluginLoaded(String),
	PluginUnloaded,
	Toast {
		title: String,
		message: String,
		kind: ToastKind,
	},
}

fn push_event_log(log: &mut VecDeque<String>, msg: String) {
	if log.len() >= 18 {
		log.pop_front();
	}
	log.push_back(msg);
}

pub(crate) fn apply_scene_pre_step(
	world: &mut PhysicsWorld,
	current_scene: SceneKind,
	step_counter: u64,
	event_log: &mut VecDeque<String>,
) {
	match current_scene {
		SceneKind::BuoyancyPool => {
			let fluid = BuoyancyFluid {
				surface: Plane {
					normal: Vec3::Y,
					distance: 0.0,
				},
				density: 1000.0,
				linear_drag: 2.5,
				angular_drag: 2.0,
				bounds: Some(Aabb::new(Vec3::new(-10.0, -4.0, -10.0), Vec3::new(10.0, 2.0, 10.0))),
				..Default::default()
			};
			let _ = world.apply_buoyancy(&fluid);
		}
		SceneKind::BuoyancyRiverCurrent => {
			let river = BuoyancyFluid {
				surface: Plane {
					normal: Vec3::Y,
					distance: 0.0,
				},
				density: 1000.0,
				flow_velocity: Vec3::new(3.5, 0.0, 0.0),
				linear_drag: 2.2,
				angular_drag: 1.5,
				bounds: Some(Aabb::new(Vec3::new(-14.0, -3.0, -6.0), Vec3::new(14.0, 2.0, 6.0))),
				..Default::default()
			};
			let _ = world.apply_buoyancy(&river);
		}
		SceneKind::ForceFieldsShowcase => {
			let _ = world.apply_gravity_zone(&GravityZoneDesc {
				region: FieldRegion::Box {
					center: Vec3::new(-12.0, 2.5, 0.0),
					half_extents: Vec3::new(2.5, 2.5, 2.5),
					orientation: Quat::IDENTITY,
				},
				acceleration: Vec3::ZERO,
				override_world_gravity: true,
				layer_mask: u32::MAX,
			});
			let _ = world.apply_wind_field(&WindFieldDesc {
				region: FieldRegion::Box {
					center: Vec3::new(0.0, 2.0, 0.0),
					half_extents: Vec3::new(2.5, 2.0, 2.5),
					orientation: Quat::IDENTITY,
				},
				velocity: Vec3::new(0.0, 2.0, 10.0),
				drag_coefficient: 1.6,
				turbulence: 2.0,
				time: (step_counter as f32) * (1.0 / 60.0),
				layer_mask: u32::MAX,
			});
			let _ = world.apply_radial_force_field(&RadialForceFieldDesc {
				center: Vec3::new(12.0, 3.5, 0.0),
				radius: 4.5,
				strength: -22.0,
				falloff: ForceFalloff::Constant,
				acceleration_mode: true,
				layer_mask: u32::MAX,
			});
			if step_counter % 180 == 60
				&& let Ok(affected) = world.apply_explosion(&ExplosionDesc {
					center: Vec3::new(11.8, 0.6, 0.0),
					radius: 4.5,
					impulse: 28.0,
					upwards_lift: 1.2,
					falloff: ForceFalloff::Linear,
					layer_mask: u32::MAX,
					occlusion_mask: u32::MAX,
				}) {
				push_event_log(
					event_log,
					format!("[#{}] EXPLOSION hit {} bodies", step_counter, affected.len()),
				);
			}
		}
		_ => {}
	}
}

pub(crate) fn compute_vehicle_autopilot(
	scene: SceneKind,
	step_counter: u64,
	vehicle: &RaycastVehicle,
) -> VehicleControl {
	let speed = vehicle.forward_speed();
	match scene {
		SceneKind::VehicleTestTrack => {
			// Phase 0: settle briefly; Phase 1: drive straight over speed bumps & ramp;
			// Phase 2: slalom weave; Phase 3: brake & handbrake turn; Phase 4: cruise back.
			let phase = step_counter % 780;
			if phase < 25 {
				VehicleControl::default()
			} else if phase < 230 {
				let throttle = if speed < 18.0 { 0.85 } else { 0.35 };
				VehicleControl {
					throttle,
					steer: 0.0,
					..Default::default()
				}
			} else if phase < 410 {
				let weave = ((phase - 230) as f32 * 0.065).sin() * 0.52;
				VehicleControl {
					throttle: if speed < 15.0 { 0.7 } else { 0.25 },
					steer: weave,
					..Default::default()
				}
			} else if phase < 470 {
				VehicleControl {
					brake: 0.9,
					..Default::default()
				}
			} else if phase < 560 {
				VehicleControl {
					throttle: 0.55,
					steer: 0.85,
					handbrake: if phase < 515 { 0.7 } else { 0.0 },
					..Default::default()
				}
			} else {
				VehicleControl {
					throttle: if speed < 16.0 { 0.75 } else { 0.3 },
					steer: ((phase - 560) as f32 * 0.03).sin() * 0.35,
					..Default::default()
				}
			}
		}
		SceneKind::VehicleTerrainSlope => {
			if step_counter < 20 {
				VehicleControl::default()
			} else {
				let t = (step_counter - 20) as f32 * 0.028;
				let steer = t.sin() * 0.42;
				let throttle = if speed < 14.0 { 0.75 } else { 0.35 };
				VehicleControl {
					throttle,
					steer,
					..Default::default()
				}
			}
		}
		_ => VehicleControl::default(),
	}
}

fn step_kcc_rig(
	world: &mut PhysicsWorld,
	scene: SceneKind,
	rig: &mut KccRig,
	step_counter: u64,
	dt: f32,
	event_log: &mut VecDeque<String>,
) {
	rig.sim_time += dt;
	let standing = Shape::Capsule {
		radius: 0.35,
		height: 1.0,
	};
	let crouched = Shape::Capsule {
		radius: 0.35,
		height: 0.3,
	};

	if let Some(pb) = rig.platform_body {
		let px = (rig.sim_time * 1.1).sin() * 2.8;
		let py = (rig.sim_time * 0.9).sin().mul_add(0.20, 0.42);
		let rot = Quat::from_rotation_y(rig.sim_time * 0.75);
		if let Ok(mut pm) = world.body_mut(pb) {
			let _ = pm.set_pose(Pose::new(Vec3::new(px, py, 0.0), rot));
		}
	}

	let (wish_horiz, jump) = match scene {
		SceneKind::KccStairsAndRamp => {
			let phase = step_counter % 440;
			let vx = if phase < 220 { 4.2 } else { -4.2 };
			(Vec3::new(vx, 0.0, 0.0), false)
		}
		SceneKind::KccMovingPlatform => {
			let jump = step_counter % 240 == 120;
			(Vec3::ZERO, jump)
		}
		SceneKind::KccPushAndCorner => {
			let phase = step_counter % 360;
			let vx = if phase < 240 { 3.8 } else { -2.2 };
			(Vec3::new(vx, 0.0, 0.0), false)
		}
		SceneKind::KccCrouchTunnel => {
			let phase = step_counter % 320;
			let vx = if phase < 160 { 3.6 } else { -3.6 };
			let x = rig.controller.position().x;
			let near_tunnel = x.abs() < 2.6;
			if near_tunnel && !rig.crouched {
				if let Ok(true) = rig.controller.try_set_shape(world, crouched) {
					rig.crouched = true;
					push_event_log(event_log, format!("[#{step_counter}] KCC crouched (tunnel)"));
				}
			} else if rig.crouched {
				if x.abs() < 1.2 && step_counter.is_multiple_of(45) {
					if let Ok(false) = rig.controller.try_set_shape(world, standing) {
						push_event_log(
							event_log,
							format!("[#{step_counter}] KCC uncrouch blocked by 1.25m ceiling"),
						);
					}
				} else if !near_tunnel
					&& let Ok(true) = rig.controller.try_set_shape(world, standing)
				{
					rig.crouched = false;
					push_event_log(event_log, format!("[#{step_counter}] KCC uncrouched (clear)"));
				}
			}
			(Vec3::new(vx, 0.0, 0.0), false)
		}
		_ => (Vec3::ZERO, false),
	};

	if rig.controller.is_grounded() {
		rig.vy = if jump { 5.8 } else { -2.0 };
	} else {
		rig.vy = (-18.0_f32).mul_add(dt, rig.vy).max(-22.0);
	}

	let disp = Vec3::new(wish_horiz.x * dt, rig.vy * dt, wish_horiz.z * dt);
	let res = rig.controller.move_character(world, disp, dt);
	if res.stepped_up && step_counter.is_multiple_of(12) {
		push_event_log(
			event_log,
			format!("[#{step_counter}] KCC step-up (y={:.2}m)", res.pose.position.y),
		);
	}
}

#[allow(clippy::too_many_arguments)]
fn step_physics_fixed_one(
	world: &mut PhysicsWorld,
	current_scene: SceneKind,
	active_vehicle: &mut Option<RaycastVehicle>,
	active_kcc: &mut Option<KccRig>,
	vehicle_autopilot: bool,
	manual_control: VehicleControl,
	sliced_meshes: &mut SlicedMeshMap,
	step_counter: &mut u64,
	event_log: &mut VecDeque<String>,
	fixed_dt: f32,
) {
	if matches!(
		current_scene,
		SceneKind::BuoyancyPool
			| SceneKind::BuoyancyRiverCurrent
			| SceneKind::ForceFieldsShowcase
			| SceneKind::VehicleTestTrack
			| SceneKind::VehicleTerrainSlope
			| SceneKind::KccStairsAndRamp
			| SceneKind::KccMovingPlatform
			| SceneKind::KccPushAndCorner
			| SceneKind::KccCrouchTunnel
	) {
		apply_scene_pre_step(world, current_scene, *step_counter, event_log);
		if let Some(veh) = active_vehicle.as_mut() {
			let ctrl = if vehicle_autopilot {
				compute_vehicle_autopilot(current_scene, *step_counter, veh)
			} else {
				manual_control
			};
			veh.set_control(ctrl);
			let _ = veh.step(world, fixed_dt);
		}
		if let Some(rig) = active_kcc.as_mut() {
			step_kcc_rig(world, current_scene, rig, *step_counter, fixed_dt, event_log);
		}
	}

	step_scene_kinematics(world, current_scene, *step_counter as f32 * fixed_dt, fixed_dt);
	world.step(fixed_dt);
	*step_counter += 1;
	let sc = *step_counter;

	if matches!(
		current_scene,
		SceneKind::BuoyancyPool
			| SceneKind::BuoyancyRiverCurrent
			| SceneKind::ForceFieldsShowcase
			| SceneKind::VehicleTestTrack
			| SceneKind::VehicleTerrainSlope
			| SceneKind::KccStairsAndRamp
			| SceneKind::KccMovingPlatform
			| SceneKind::KccPushAndCorner
			| SceneKind::KccCrouchTunnel
	) {
		return;
	}

	let events: Vec<String> = world
		.last_collision_events()
		.iter()
		.take(6)
		.map(|ev| match ev {
			CollisionEvent::CollisionEnter { body_a, body_b, .. } => {
				format!("[#{}] Enter {:?} <-> {:?}", sc, body_a, body_b)
			}
			CollisionEvent::CollisionExit { body_a, body_b } => {
				format!("[#{}] Exit  {:?} <-> {:?}", sc, body_a, body_b)
			}
			CollisionEvent::TriggerEnter { body_a, body_b } => {
				format!("[#{}] Trig+ {:?} <- {:?}", sc, body_a, body_b)
			}
			CollisionEvent::TriggerExit { body_a, body_b } => {
				format!("[#{}] Trig- {:?} <- {:?}", sc, body_a, body_b)
			}
		})
		.collect();
	for msg in events {
		push_event_log(event_log, msg);
	}

	let breaks: Vec<String> = world
		.last_joint_break_events()
		.iter()
		.map(|ev| format!("[#{}] JOINT BROKEN {:?} (imp={:.1})", sc, ev.joint, ev.break_impulse))
		.collect();
	for msg in breaks {
		push_event_log(event_log, msg);
	}

	if matches!(
		current_scene,
		SceneKind::VoronoiFracture | SceneKind::GlassBulletFracture
	) && world.body_count() < 120
	{
		let (impulse_threshold, base_cells, concentration) = if current_scene == SceneKind::GlassBulletFracture {
			(10.0, 12_usize, 4.0)
		} else {
			(55.0, 8_usize, 2.5)
		};
		let mut shatter_targets: Vec<(BodyHandle, Vec3, Vec3, f32)> = Vec::new();
		for ev in world.last_contact_impulse_events() {
			if ev.total_normal_impulse < impulse_threshold {
				continue;
			}
			for h in [ev.body_a, ev.body_b] {
				if let Ok(v) = world.body(h)
					&& v.body_type() == BodyType::Dynamic
					&& !v.collider.is_trigger
					&& matches!(v.collider.shape, Shape::Box { .. })
					&& v.mass_props.mass >= 3.0
					&& !shatter_targets.iter().any(|&(bh, _, _, _)| bh == h)
				{
					let push_dir = if h == ev.body_a { ev.normal } else { -ev.normal };
					shatter_targets.push((h, ev.impact_point, push_dir, ev.total_normal_impulse));
				}
			}
		}
		for (h, impact_point, push_dir, imp) in shatter_targets {
			let excess = (imp - impulse_threshold).max(0.0);
			let cell_count = (base_cells + (excess * 0.35) as usize).clamp(base_cells, 28);
			let pattern = VoronoiPattern::ImpactClustered {
				impact_point,
				cell_count,
				concentration,
				seed: sc,
			};
			let opts = FractureOptions {
				outward_impulse: 0.0,
				..FractureOptions::default()
			};
			if let Ok(Some(res)) = world.fracture_body(h, &pattern, opts) {
				sliced_meshes.remove(&h);
				let count = res.pieces.len();
				for fp in res.pieces {
					if let Ok(mut shard) = world.body_mut(fp.body) {
						let dist = (shard.pose().position - impact_point).length();
						let falloff = 1.0 / (dist * dist).mul_add(4.0, 1.0);
						let _ = shard.apply_linear_impulse(push_dir * (excess * 0.15 * falloff));
					}
					sliced_meshes.insert(fp.body, Arc::new((fp.piece.mesh_vertices, fp.piece.mesh_indices)));
				}
				push_event_log(
					event_log,
					format!("[#{}] IMPACT SHATTER {:?} -> {} shards (imp={:.1})", sc, h, count, imp),
				);
			}
		}
	}
}

fn sync_contact_impulse_events(world: &mut PhysicsWorld, scene: SceneKind) {
	world.set_contact_impulse_events_enabled(matches!(
		scene,
		SceneKind::VoronoiFracture | SceneKind::GlassBulletFracture
	));
}

fn apply_initial_bullet_speed(world: &mut PhysicsWorld, scene: SceneKind, bullet_speed: f32) {
	if scene != SceneKind::GlassBulletFracture {
		return;
	}
	let bullets: Vec<BodyHandle> = world
		.iter_bodies()
		.filter(|v| v.body_type() == BodyType::Dynamic && matches!(v.collider.shape, Shape::Sphere { .. }))
		.map(|v| v.handle)
		.collect();
	for h in bullets {
		if let Ok(mut b) = world.body_mut(h) {
			let _ = b.set_linear_velocity(Vec3::new(bullet_speed, 0.0, 0.0));
		}
	}
}

pub fn spawn_physics_thread(
	cmd_rx: Receiver<PhysicsCommand>,
	ui_tx: Sender<UiNotice>,
	latest_frame: Arc<Mutex<Arc<RenderFrameData>>>,
	sim_gen: Arc<AtomicU64>,
	render_signal: Arc<RenderSignal>,
	wake_ui: Arc<dyn Fn() + Send + Sync>,
) -> thread::JoinHandle<()> {
	thread::Builder::new()
		.name("baryon-observer-sim".to_owned())
		.spawn(move || {
			let mut backend = BaryonBackend::new();
			let mut secondary_backend: Option<Box<dyn PhysicsBackend>> = None;
			let mut secondary_profile: Option<StepProfile> = None;
			let mut current_scene = SceneKind::MassRatioStack100to1;
			let (mut active_vehicle, mut active_kcc) = backend.load_scene_full(current_scene);
			sync_contact_impulse_events(backend.world_mut(), current_scene);
			let mut vehicle_autopilot = true;
			let mut manual_vehicle_control = VehicleControl::default();

			let mut paused = false;
			let mut sim_speed = 1.0_f32;
			let mut bullet_speed = 90.0_f32;
			let mut saved_snapshot: Option<WorldSnapshot> = None;
			let mut sliced_meshes = SlicedMeshMap::new();
			let mut slice_counter = 0_u64;
			let mut fracture_counter = 0_u64;
			let mut event_log: VecDeque<String> = VecDeque::with_capacity(32);
			let mut step_counter = 0_u64;
			let mut sim_accum = 0.0_f32;
			let mut rewind_buf = RewindBuffer::new(REWIND_CAPACITY);
			push_event_log(&mut event_log, format!("Loaded: {}", current_scene.name()));
			let mut startup_plugin_name: Option<String> = None;
			for plugin_path in discover_plugin_paths(Path::new("plugins")) {
				match DynamicPluginBackend::load(&plugin_path) {
					Ok(mut plugin) => {
						let eng_name = plugin.name().to_owned();
						plugin.load_scene(current_scene);
						push_event_log(
							&mut event_log,
							format!("Loaded engine plugin: {eng_name} ({})", plugin_path.display()),
						);
						secondary_backend = Some(Box::new(plugin));
						startup_plugin_name = Some(eng_name);
						break;
					}
					Err(err) => push_event_log(&mut event_log, format!("Plugin skipped: {err}")),
				}
			}
			rewind_buf.push(backend.world(), step_counter, &sliced_meshes);

			let send_notice = |notice: UiNotice| {
				let _ = ui_tx.send(notice);
				wake_ui();
			};
			if let Some(eng_name) = startup_plugin_name {
				send_notice(UiNotice::PluginLoaded(eng_name));
			}

			let publish = |b: &BaryonBackend,
			               sec: Option<&dyn PhysicsBackend>,
			               sec_prof: Option<StepProfile>,
			               meshes: &SlicedMeshMap,
			               sc: u64,
			               is_paused: bool,
			               log: &VecDeque<String>,
			               veh: Option<&RaycastVehicle>,
			               kcc: Option<&KccRig>,
			               autopilot: bool,
			               rewind: &RewindBuffer| {
				let mut frame = RenderFrameData::from_world_with_vehicle(
					b.world(),
					meshes,
					sc,
					is_paused,
					log.iter().cloned().collect(),
					veh,
					autopilot,
				);
				if let Some(rig) = kcc {
					frame.attach_kcc(&rig.controller);
				}
				if let Some(sec_engine) = sec {
					frame.attach_comparison(
						sec_engine.extract_bodies(),
						sec_prof,
						Some(sec_engine.name().to_owned()),
					);
				}
				frame.attach_timeline(rewind.cursor(), rewind.len());
				let snap = Arc::new(frame);
				if let Ok(mut guard) = latest_frame.lock() {
					*guard = snap;
				}
				sim_gen.fetch_add(1, Ordering::Release);
				render_signal.notify();
			};

			send_notice(UiNotice::SyncSettings {
				settings: *backend.world().settings(),
				scene: current_scene,
			});
			publish(
				&backend,
				secondary_backend.as_deref(),
				secondary_profile,
				&sliced_meshes,
				step_counter,
				paused,
				&event_log,
				active_vehicle.as_ref(),
				active_kcc.as_ref(),
				vehicle_autopilot,
				&rewind_buf,
			);

			let mut last_tick = Instant::now();
			let target_frame = Duration::from_micros(16_667);

			loop {
				let mut should_exit = false;
				let mut state_mutated = false;

				let first_cmd = if paused {
					match cmd_rx.recv_timeout(Duration::from_millis(16)) {
						Ok(cmd) => Some(cmd),
						Err(mpsc::RecvTimeoutError::Timeout) => None,
						Err(mpsc::RecvTimeoutError::Disconnected) => {
							should_exit = true;
							None
						}
					}
				} else {
					match cmd_rx.try_recv() {
						Ok(cmd) => Some(cmd),
						Err(mpsc::TryRecvError::Empty) => None,
						Err(mpsc::TryRecvError::Disconnected) => {
							should_exit = true;
							None
						}
					}
				};

				let mut pending = Vec::new();
				if let Some(c) = first_cmd {
					pending.push(c);
				}
				while let Ok(c) = cmd_rx.try_recv() {
					pending.push(c);
				}

				for cmd in pending {
					match cmd {
						PhysicsCommand::TogglePause => {
							paused = !paused;
							sim_accum = 0.0;
							last_tick = Instant::now();
							send_notice(UiNotice::PauseChanged(paused));
							state_mutated = true;
						}
						PhysicsCommand::SingleStep => {
							paused = true;
							sim_accum = 0.0;
							send_notice(UiNotice::PauseChanged(true));
							let fixed_dt = backend.world().settings().fixed_time_step;
							step_physics_fixed_one(
								backend.world_mut(),
								current_scene,
								&mut active_vehicle,
								&mut active_kcc,
								vehicle_autopilot,
								manual_vehicle_control,
								&mut sliced_meshes,
								&mut step_counter,
								&mut event_log,
								fixed_dt,
							);
							if let Some(sec) = secondary_backend.as_mut() {
								secondary_profile = Some(sec.step(fixed_dt));
							}
							rewind_buf.push(backend.world(), step_counter, &sliced_meshes);
							state_mutated = true;
						}
						PhysicsCommand::StepBack => {
							paused = true;
							sim_accum = 0.0;
							send_notice(UiNotice::PauseChanged(true));
							if let Some(entry) = rewind_buf.step_back() {
								backend.world_mut().load_snapshot(&entry.snapshot);
								sliced_meshes = entry.sliced_meshes.clone();
								step_counter = entry.step;
								state_mutated = true;
							}
						}
						PhysicsCommand::ScrubToIndex(idx) => {
							paused = true;
							sim_accum = 0.0;
							send_notice(UiNotice::PauseChanged(true));
							if let Some(entry) = rewind_buf.seek(idx) {
								backend.world_mut().load_snapshot(&entry.snapshot);
								sliced_meshes = entry.sliced_meshes.clone();
								step_counter = entry.step;
								state_mutated = true;
							}
						}
						PhysicsCommand::ResetScene => {
							let (v, k) = backend.load_scene_full(current_scene);
							sync_contact_impulse_events(backend.world_mut(), current_scene);
							if let Some(sec) = secondary_backend.as_mut() {
								sec.load_scene(current_scene);
								secondary_profile = None;
							}
							active_vehicle = v;
							active_kcc = k;
							apply_initial_bullet_speed(backend.world_mut(), current_scene, bullet_speed);
							event_log.clear();
							sliced_meshes.clear();
							slice_counter = 0;
							fracture_counter = 0;
							step_counter = 0;
							sim_accum = 0.0;
							saved_snapshot = None;
							rewind_buf.clear();
							rewind_buf.push(backend.world(), step_counter, &sliced_meshes);
							push_event_log(&mut event_log, format!("Reset: {}", current_scene.name()));
							last_tick = Instant::now();
							send_notice(UiNotice::SyncSettings {
								settings: *backend.world().settings(),
								scene: current_scene,
							});
							send_notice(UiNotice::Toast {
								title: "Scene Reset".to_owned(),
								message: current_scene.name().to_owned(),
								kind: ToastKind::Info,
							});
							state_mutated = true;
						}
						PhysicsCommand::SelectScene(scene) => {
							current_scene = scene;
							let (v, k) = backend.load_scene_full(current_scene);
							sync_contact_impulse_events(backend.world_mut(), current_scene);
							if let Some(sec) = secondary_backend.as_mut() {
								sec.load_scene(current_scene);
								secondary_profile = None;
							}
							active_vehicle = v;
							active_kcc = k;
							apply_initial_bullet_speed(backend.world_mut(), current_scene, bullet_speed);
							event_log.clear();
							sliced_meshes.clear();
							slice_counter = 0;
							fracture_counter = 0;
							step_counter = 0;
							sim_accum = 0.0;
							saved_snapshot = None;
							rewind_buf.clear();
							rewind_buf.push(backend.world(), step_counter, &sliced_meshes);
							push_event_log(&mut event_log, format!("Loaded: {}", current_scene.name()));
							last_tick = Instant::now();
							send_notice(UiNotice::SyncSettings {
								settings: *backend.world().settings(),
								scene: current_scene,
							});
							send_notice(UiNotice::Toast {
								title: "Scene Loaded".to_owned(),
								message: current_scene.name().to_owned(),
								kind: ToastKind::Info,
							});
							state_mutated = true;
						}
						PhysicsCommand::LoadPlugin(path) => {
							match DynamicPluginBackend::load(&path) {
								Ok(mut plugin) => {
									let eng_name = plugin.name().to_owned();
									plugin.load_scene(current_scene);
									secondary_backend = Some(Box::new(plugin));
									secondary_profile = None;
									let msg = format!("Loaded engine plugin '{eng_name}' from {}", path.display());
									push_event_log(&mut event_log, msg);
									send_notice(UiNotice::PluginLoaded(eng_name.clone()));
									send_notice(UiNotice::Toast {
										title: "Engine Loaded".to_owned(),
										message: format!("{eng_name} ready for comparison."),
										kind: ToastKind::Success,
									});
								}
								Err(err) => {
									push_event_log(&mut event_log, format!("Plugin load failed: {err}"));
									send_notice(UiNotice::Toast {
										title: "Plugin Error".to_owned(),
										message: err,
										kind: ToastKind::Warning,
									});
								}
							}
							state_mutated = true;
						}
						PhysicsCommand::UnloadPlugin => {
							if let Some(prev) = secondary_backend.take() {
								let prev_name = prev.name().to_owned();
								drop(prev);
								secondary_profile = None;
								push_event_log(&mut event_log, format!("Unloaded engine plugin: {prev_name}"));
								send_notice(UiNotice::PluginUnloaded);
								send_notice(UiNotice::Toast {
									title: "Engine Unloaded".to_owned(),
									message: format!("Detached {prev_name}."),
									kind: ToastKind::Info,
								});
								state_mutated = true;
							}
						}
						PhysicsCommand::SetViewMode(mode) => {
							let label = match mode {
								1 => "Ghost",
								2 => "Split",
								_ => "Single",
							};
							if secondary_backend.is_none() && mode != 0 {
								push_event_log(
									&mut event_log,
									format!("View mode '{label}' ready (load a second engine plugin to compare)."),
								);
								state_mutated = true;
							}
						}
						PhysicsCommand::SaveSnapshot => {
							saved_snapshot = Some(backend.world().save_snapshot());
							push_event_log(&mut event_log, "Snapshot saved.".to_owned());
							send_notice(UiNotice::Toast {
								title: "Snapshot Saved".to_owned(),
								message: "Current physics state captured.".to_owned(),
								kind: ToastKind::Success,
							});
							state_mutated = true;
						}
						PhysicsCommand::LoadSnapshot => {
							if let Some(snap) = saved_snapshot.as_ref() {
								backend.world_mut().load_snapshot(snap);
								sliced_meshes.clear();
								push_event_log(&mut event_log, "Snapshot restored.".to_owned());
								send_notice(UiNotice::Toast {
									title: "Snapshot Restored".to_owned(),
									message: "World state restored from snapshot.".to_owned(),
									kind: ToastKind::Info,
								});
							} else {
								send_notice(UiNotice::Toast {
									title: "No Snapshot".to_owned(),
									message: "Save a snapshot first.".to_owned(),
									kind: ToastKind::Warning,
								});
							}
							state_mutated = true;
						}
						PhysicsCommand::DropBox => {
							let _ = backend.world_mut().create_body(BodyDesc {
								pose: Pose::from_position(Vec3::new(0.0, 8.0, 0.0)),
								shape: Shape::Box {
									half_extents: Vec3::splat(0.45),
								},
								..Default::default()
							});
							push_event_log(&mut event_log, "Dropped Box at (0, 8, 0)".to_owned());
							state_mutated = true;
						}
						PhysicsCommand::DropSphere => {
							let _ = backend.world_mut().create_body(BodyDesc {
								pose: Pose::from_position(Vec3::new(0.2, 8.0, 0.0)),
								shape: Shape::Sphere { radius: 0.45 },
								..Default::default()
							});
							push_event_log(&mut event_log, "Dropped Sphere at (0.2, 8, 0)".to_owned());
							state_mutated = true;
						}
						PhysicsCommand::SliceBodies => {
							let world = backend.world_mut();
							let dynamic_targets: Vec<(BodyHandle, Vec3, f32)> = world
								.iter_bodies()
								.filter(|v| v.body_type() == BodyType::Dynamic && !v.collider.is_trigger)
								.map(|v| (v.handle, v.pose.position, v.mass_props.mass))
								.collect();
							if !dynamic_targets.is_empty() {
								let normals = [
									Vec3::new(1.0, 0.55, 0.0),
									Vec3::new(-0.4, 1.0, 0.45),
									Vec3::new(0.0, 0.25, 1.0),
									Vec3::new(0.85, -0.35, 0.4),
									Vec3::X,
								];
								let cut_normal = normals[(slice_counter as usize) % normals.len()];
								slice_counter += 1;
								let mut cut_count = 0_usize;
								for (h, pos, mass) in dynamic_targets {
									let Some(plane) = Plane::try_from_point_normal(pos, cut_normal) else {
										continue;
									};
									let opts = SliceOptions {
										separation_impulse: (mass * 0.35).min(1.6),
										..SliceOptions::default()
									};
									if let Ok(Some(res)) = world.slice_body(h, plane, opts) {
										sliced_meshes.remove(&h);
										if !matches!(res.positive_piece.shape, Shape::Box { .. }) {
											sliced_meshes.insert(
												res.positive_body,
												Arc::new((
													res.positive_piece.mesh_vertices,
													res.positive_piece.mesh_indices,
												)),
											);
										}
										if !matches!(res.negative_piece.shape, Shape::Box { .. }) {
											sliced_meshes.insert(
												res.negative_body,
												Arc::new((
													res.negative_piece.mesh_vertices,
													res.negative_piece.mesh_indices,
												)),
											);
										}
										cut_count += 1;
									}
								}
								if cut_count > 0 {
									push_event_log(
										&mut event_log,
										format!("Sliced {} bodies (+{} pcs)", cut_count, cut_count),
									);
									send_notice(UiNotice::Toast {
										title: "Sliced!".to_owned(),
										message: format!("Split {} bodies into {} pieces.", cut_count, cut_count * 2),
										kind: ToastKind::Success,
									});
									state_mutated = true;
								}
							}
						}
						PhysicsCommand::FractureBodies => {
							let world = backend.world_mut();
							let dynamic_targets: Vec<(BodyHandle, f32)> = world
								.iter_bodies()
								.filter(|v| {
									v.body_type() == BodyType::Dynamic
										&& !v.collider.is_trigger
										&& v.mass_props.mass >= 0.4
								})
								.map(|v| (v.handle, v.mass_props.mass))
								.collect();
							if dynamic_targets.is_empty() {
								push_event_log(&mut event_log, "Fracture skipped: no shatterable dynamic bodies.".to_owned());
								send_notice(UiNotice::Toast {
									title: "Fracture Skipped".to_owned(),
									message: "No shatterable dynamic bodies found.".to_owned(),
									kind: ToastKind::Warning,
								});
								state_mutated = true;
							} else if world.body_count() >= 160 {
								push_event_log(
									&mut event_log,
									format!("Fracture skipped: body cap reached ({}/160).", world.body_count()),
								);
								send_notice(UiNotice::Toast {
									title: "Body Cap Reached".to_owned(),
									message: "Reset scene to fracture more bodies (cap: 160).".to_owned(),
									kind: ToastKind::Warning,
								});
								state_mutated = true;
							} else {
								fracture_counter += 1;
								let pattern = VoronoiPattern::Uniform {
									cell_count: 8,
									seed: 100 + fracture_counter,
								};
								let mut shattered = 0_usize;
								let mut total_shards = 0_usize;
								for (h, mass) in dynamic_targets {
									let opts = FractureOptions {
										outward_impulse: (mass * 0.6).min(4.0),
										..FractureOptions::default()
									};
									match world.fracture_body(h, &pattern, opts) {
										Ok(Some(res)) => {
											sliced_meshes.remove(&h);
											total_shards += res.pieces.len();
											for fp in res.pieces {
												sliced_meshes.insert(
													fp.body,
													Arc::new((fp.piece.mesh_vertices, fp.piece.mesh_indices)),
												);
											}
											shattered += 1;
										}
										Ok(None) => {}
										Err(err) => {
											push_event_log(&mut event_log, format!("Fracture error on {h:?}: {err}"));
										}
									}
								}
								if shattered > 0 {
									push_event_log(
										&mut event_log,
										format!("Fractured {} bodies -> {} shards", shattered, total_shards),
									);
									send_notice(UiNotice::Toast {
										title: "Fractured!".to_owned(),
										message: format!(
											"Shattered {} bodies into {} Voronoi shards.",
											shattered, total_shards
										),
										kind: ToastKind::Success,
									});
									state_mutated = true;
								} else {
									push_event_log(&mut event_log, "Fracture produced no valid shards.".to_owned());
									state_mutated = true;
								}
							}
						}
						PhysicsCommand::FireBullet => {
							let _ = backend.world_mut().create_body(BodyDesc {
								pose: Pose::from_position(Vec3::new(-6.0, 1.35, 0.0)),
								shape: Shape::Sphere { radius: 0.08 },
								mass: 0.5,
								linear_velocity: Vec3::new(bullet_speed, 0.0, 0.0),
								gravity_scale: 0.0,
								use_ccd: true,
								..Default::default()
							});
							push_event_log(&mut event_log, format!("Fired CCD Bullet at {:.0} m/s", bullet_speed));
							state_mutated = true;
						}
						PhysicsCommand::SetBulletSpeed(v) => {
							bullet_speed = v.clamp(5.0, 250.0);
							if current_scene == SceneKind::GlassBulletFracture {
								let world = backend.world_mut();
								let bullets: Vec<BodyHandle> = world
									.iter_bodies()
									.filter(|b| {
										b.body_type() == BodyType::Dynamic
											&& matches!(b.collider.shape, Shape::Sphere { .. })
											&& b.pose.position.x < -0.1
									})
									.map(|b| b.handle)
									.collect();
								for h in bullets {
									if let Ok(mut b) = world.body_mut(h) {
										let _ = b.set_linear_velocity(Vec3::new(bullet_speed, 0.0, 0.0));
									}
								}
							}
						}
						PhysicsCommand::SetSimSpeed(v) => {
							sim_speed = v.clamp(0.1, 2.0);
						}
						PhysicsCommand::SetSleeping(v) => {
							let mut cfg = *backend.world().settings();
							cfg.set_sleeping(v);
							backend.world_mut().set_settings(cfg);
						}
						PhysicsCommand::SetSpeculative(v) => {
							let mut cfg = *backend.world().settings();
							cfg.set_speculative_contacts(v);
							backend.world_mut().set_settings(cfg);
						}
						PhysicsCommand::SetGyro(v) => {
							let mut cfg = *backend.world().settings();
							cfg.set_gyroscopic_torque(v);
							backend.world_mut().set_settings(cfg);
						}
						PhysicsCommand::SetVelIters(v) => {
							let mut cfg = *backend.world().settings();
							cfg.velocity_iterations = v.clamp(4, 40);
							backend.world_mut().set_settings(cfg);
						}
						PhysicsCommand::SetThreads(v) => {
							let mut cfg = *backend.world().settings();
							cfg.thread_count = v.clamp(1, 8);
							backend.world_mut().set_settings(cfg);
						}
						PhysicsCommand::SetVehicleAutopilot(enabled) => {
							vehicle_autopilot = enabled;
							push_event_log(
								&mut event_log,
								format!("Vehicle mode: {}", if enabled { "Autopilot" } else { "Manual" }),
							);
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleThrottle(v) => {
							manual_vehicle_control.throttle = v.clamp(-1.0, 1.0);
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleSteer(v) => {
							manual_vehicle_control.steer = v.clamp(-1.0, 1.0);
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleBrake(pressed) => {
							manual_vehicle_control.brake = if pressed { 1.0 } else { 0.0 };
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleHandbrake(pressed) => {
							manual_vehicle_control.handbrake = if pressed { 1.0 } else { 0.0 };
							state_mutated = true;
						}
						PhysicsCommand::SetVehicleCastMode(mode) => {
							if let Some(veh) = active_vehicle.as_mut() {
								veh.set_wheel_cast_mode(mode);
								push_event_log(&mut event_log, format!("Wheel cast: {mode:?}"));
								state_mutated = true;
							}
						}
						PhysicsCommand::Shutdown => {
							should_exit = true;
						}
					}
				}

				if should_exit {
					break;
				}

				let world = backend.world_mut();
				if !paused {
					let now = Instant::now();
					let real_dt = (now - last_tick).as_secs_f32().clamp(0.0, 0.05);
					last_tick = now;
					let fixed_dt = world.settings().fixed_time_step;
					sim_accum += real_dt * sim_speed;
					let mut sub_left = world.settings().max_sub_steps;
					while sim_accum >= fixed_dt && sub_left > 0 {
						sub_left -= 1;
						sim_accum -= fixed_dt;
						step_physics_fixed_one(
							world,
							current_scene,
							&mut active_vehicle,
							&mut active_kcc,
							vehicle_autopilot,
							manual_vehicle_control,
							&mut sliced_meshes,
							&mut step_counter,
							&mut event_log,
							fixed_dt,
						);
						if let Some(sec) = secondary_backend.as_mut() {
							secondary_profile = Some(sec.step(fixed_dt));
						}
						rewind_buf.push(world, step_counter, &sliced_meshes);
						state_mutated = true;
					}
					if sub_left == 0 {
						sim_accum = 0.0;
					}
				}

				if state_mutated {
					publish(
						&backend,
						secondary_backend.as_deref(),
						secondary_profile,
						&sliced_meshes,
						step_counter,
						paused,
						&event_log,
						active_vehicle.as_ref(),
						active_kcc.as_ref(),
						vehicle_autopilot,
						&rewind_buf,
					);
				}

				if !paused {
					let elapsed = last_tick.elapsed();
					if elapsed < target_frame {
						thread::sleep((target_frame - elapsed).min(Duration::from_millis(4)));
					} else {
						// Heavy physics step: yield briefly so Nimbus UI and the 3D render worker never starve.
						thread::sleep(Duration::from_millis(2));
					}
				}
			}
		})
		.expect("Failed to spawn baryon-observer-sim thread")
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::scenes::load_scene_full;

	#[test]
	fn diag_tall_tower_sleep() {
		let mut world = PhysicsWorld::new();
		let _ = load_scene_full(&mut world, SceneKind::TallTower25);
		let dt = world.settings().fixed_time_step;
		eprintln!(
			"settings: sleeping={} lin_thresh={} ang_thresh={} time_to_sleep={} fixed_dt={}",
			world.settings().sleeping_enabled(),
			world.settings().sleep_linear_threshold,
			world.settings().sleep_angular_threshold,
			world.settings().time_to_sleep,
			dt
		);
		let mut first_all_sleep = None;
		for frame in 1..=900_u32 {
			world.step(dt);
			let mut dyn_count = 0_usize;
			let mut sleeping = 0_usize;
			let mut max_v = 0.0_f32;
			let mut max_w = 0.0_f32;
			let mut min_timer = f32::MAX;
			for b in world.iter_bodies() {
				if b.body_type() != BodyType::Dynamic {
					continue;
				}
				dyn_count += 1;
				if b.is_sleeping() {
					sleeping += 1;
				}
				max_v = max_v.max(b.motion.linear_velocity.length());
				max_w = max_w.max(b.motion.angular_velocity.length());
				min_timer = min_timer.min(b.state.sleep_timer);
			}
			if frame == 60 || frame == 120 || frame == 240 || frame == 480 || frame == 800 || frame == 900 {
				eprintln!(
					"frame {frame:4}: sleep={sleeping}/{dyn_count} max_v={max_v:.6} max_w={max_w:.6} min_timer={min_timer:.3}"
				);
			}
			if sleeping == dyn_count && dyn_count > 0 && first_all_sleep.is_none() {
				first_all_sleep = Some(frame);
				eprintln!("ALL SLEEPING at frame {frame}!");
			}
		}
		assert!(first_all_sleep.is_some(), "TallTower25 did not sleep within 900 frames");
	}
}
