// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Headless shared simulation scene builders for Baryon tests, benchmarks, and observer.

#![allow(missing_docs)]

use baryon_collision::{CompoundChild, HeightfieldData, Shape, StaticMeshData};
use baryon_core::{BodyHandle, BodyType, LockAxis};
use baryon_dynamics::{
	BodyDesc, CharacterControllerConfig, JointDesc, KinematicCharacterController, PhysicsWorld, RaycastVehicle,
	RaycastVehicleDesc, WheelCastMode,
};
use baryon_math::{Pose, Quat, Vec3};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct KccRig {
	pub controller: KinematicCharacterController,
	pub platform_body: Option<BodyHandle>,
	pub vy: f32,
	pub crouched: bool,
	pub sim_time: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneKind {
	// A. Professional Rigid-Body Stress & Accuracy
	MassRatioStack100to1,
	Pyramid15x15,
	TallTower25,
	FrictionRampSweep,
	DynamicRain2000,
	ThinWallCcdMatrix,
	// B. Joints & Constraints
	HeavyChainPcg,
	JointBreakage,
	RevoluteAndPrismatic,
	SpringAndConeTwist,
	NewtonsCradle,
	// C. Dynamic, Kinematic & Static Interactions
	KinematicPlatformCarry,
	KinematicSweeperFan,
	KinematicCrusher,
	StaticMazeDynamicStress,
	// D. Unique Visual Showcase Scenes
	WreckingBallPyramid,
	SpiralDominoCascade,
	DzhanibekovGyro,
	// E. Feature-Specific Demos
	StaticMeshFloor,
	TriggerSensors,
	SlicingShowcase,
	VoronoiFracture,
	GlassBulletFracture,
	BuoyancyPool,
	BuoyancyRiverCurrent,
	ForceFieldsShowcase,
	VehicleTestTrack,
	VehicleTerrainSlope,
	KccStairsAndRamp,
	KccMovingPlatform,
	KccPushAndCorner,
	KccCrouchTunnel,
	// F. Industry-Standard Benchmark Scenes (Jolt PerformanceTest / PEEL)
	ConvexVsMesh,
	RagdollPile,
}

impl SceneKind {
	pub const ALL: [Self; 34] = [
		// A. Professional Rigid-Body Stress & Accuracy (0..=5)
		Self::MassRatioStack100to1,
		Self::Pyramid15x15,
		Self::TallTower25,
		Self::FrictionRampSweep,
		Self::DynamicRain2000,
		Self::ThinWallCcdMatrix,
		// B. Joints & Constraints (6..=10)
		Self::HeavyChainPcg,
		Self::JointBreakage,
		Self::RevoluteAndPrismatic,
		Self::SpringAndConeTwist,
		Self::NewtonsCradle,
		// C. Dynamic, Kinematic & Static Interactions (11..=14)
		Self::KinematicPlatformCarry,
		Self::KinematicSweeperFan,
		Self::KinematicCrusher,
		Self::StaticMazeDynamicStress,
		// D. Unique Visual Showcase Scenes (15..=17)
		Self::WreckingBallPyramid,
		Self::SpiralDominoCascade,
		Self::DzhanibekovGyro,
		// E. Feature-Specific Demos (18..=31)
		Self::StaticMeshFloor,
		Self::TriggerSensors,
		Self::SlicingShowcase,
		Self::VoronoiFracture,
		Self::GlassBulletFracture,
		Self::BuoyancyPool,
		Self::BuoyancyRiverCurrent,
		Self::ForceFieldsShowcase,
		Self::VehicleTestTrack,
		Self::VehicleTerrainSlope,
		Self::KccStairsAndRamp,
		Self::KccMovingPlatform,
		Self::KccPushAndCorner,
		Self::KccCrouchTunnel,
		// F. Industry-Standard Benchmark Scenes (32..=33)
		Self::ConvexVsMesh,
		Self::RagdollPile,
	];

	#[must_use]
	pub const fn name(self) -> &'static str {
		match self {
			Self::MassRatioStack100to1 => "Mass Ratio Stack (100:1 & 1:10:100)",
			Self::Pyramid15x15 => "Pyramid 15x15 (120 Boxes)",
			Self::TallTower25 => "Tall Tower (25 Tiers)",
			Self::FrictionRampSweep => "Friction Ramp Sweep (0.0 - 0.9)",
			Self::DynamicRain2000 => "Dynamic Rain (2000 Mixed Bodies)",
			Self::ThinWallCcdMatrix => "Thin Wall CCD Matrix (50 - 800 m/s)",
			Self::HeavyChainPcg => "Heavy Chain (BallSocket PCG)",
			Self::JointBreakage => "Joint Breakage (Cantilever)",
			Self::RevoluteAndPrismatic => "Revolute Hinge & Prismatic Slider",
			Self::SpringAndConeTwist => "Spring Suspension & ConeTwist",
			Self::NewtonsCradle => "Newton's Cradle (Elastic Transfer)",
			Self::KinematicPlatformCarry => "Kinematic Platform Carry",
			Self::KinematicSweeperFan => "Kinematic Sweeper Fan (15 rad/s)",
			Self::KinematicCrusher => "Kinematic Crusher (Opposing Pistons)",
			Self::StaticMazeDynamicStress => "Static Maze vs Dynamic Stress (529/200)",
			Self::WreckingBallPyramid => "Wrecking Ball vs Pyramid",
			Self::SpiralDominoCascade => "Spiral Domino Cascade (60x)",
			Self::DzhanibekovGyro => "Dzhanibekov Effect (RK4 Gyro)",
			Self::StaticMeshFloor => "StaticMesh Floor & Primitives",
			Self::TriggerSensors => "Trigger Sensors & Events",
			Self::SlicingShowcase => "Dynamic Slicing Showcase",
			Self::VoronoiFracture => "Voronoi Impact Fracture",
			Self::GlassBulletFracture => "Bullet vs Glass Pane",
			Self::BuoyancyPool => "Buoyancy Pool & Righting Torque",
			Self::BuoyancyRiverCurrent => "Buoyant River Current & Shards",
			Self::ForceFieldsShowcase => "Force Fields (Zero-G, Wind, Blast)",
			Self::VehicleTestTrack => "Raycast Vehicle — Test Track & Obstacles",
			Self::VehicleTerrainSlope => "Raycast Vehicle — Terrain & Hills",
			Self::KccStairsAndRamp => "KCC — Stairs, Ramp & Steep Slope",
			Self::KccMovingPlatform => "KCC — Moving & Rotating Platform",
			Self::KccPushAndCorner => "KCC — Dynamic Push Crates & V-Corner",
			Self::KccCrouchTunnel => "KCC — Crouch Tunnel & Ceiling Check",
			Self::ConvexVsMesh => "Convex vs. Triangle Mesh (484 Bodies / 2048 Tris)",
			Self::RagdollPile => "Ragdoll Pile (16 Articulated Ragdolls)",
		}
	}

	#[must_use]
	pub const fn description(self) -> &'static str {
		match self {
			Self::MassRatioStack100to1 => {
				"1 kg base supporting a 100 kg box alongside a 1:10:100 stack testing solver mass-ratio stability."
			}
			Self::Pyramid15x15 => {
				"15-tier wide pyramid (120 boxes) testing horizontal friction and vertical pressure propagation."
			}
			Self::TallTower25 => {
				"25-tier narrow vertical stack testing numerical drift, jitter, and sleeping."
			}
			Self::FrictionRampSweep => {
				"22-degree inclined ramp with 10 boxes spanning friction 0.0 to 0.9 in 0.1 steps."
			}
			Self::DynamicRain2000 => {
				"2000 mixed boxes and spheres dropping into a walled bowl to stress broadphase, narrowphase, and settling."
			}
			Self::ThinWallCcdMatrix => {
				"4x4 matrix of thin walls (0.02m - 0.20m) struck by fast spheres (50 - 800 m/s) testing linear CCD."
			}
			Self::HeavyChainPcg => {
				"6-link BallSocket chain with a heavy 50kg wrecking ball solved via Block-Jacobi PCG."
			}
			Self::JointBreakage => "Cantilever Fixed joint that snaps under heavy load and drops freely.",
			Self::RevoluteAndPrismatic => "Motorized Revolute hinge and limited Prismatic slider side by side.",
			Self::SpringAndConeTwist => "Soft damped Spring mass and ConeTwist pendulum with swing/twist limits.",
			Self::NewtonsCradle => {
				"6-sphere Newton's Cradle with V-suspended distance joints and elastic momentum transfer."
			}
			Self::KinematicPlatformCarry => {
				"Oscillating horizontal kinematic platform carrying 10 dynamic boxes."
			}
			Self::KinematicSweeperFan => {
				"Fast-rotating kinematic bar (15 rad/s) sweeping through 48 dynamic boxes and spheres."
			}
			Self::KinematicCrusher => {
				"Two opposing kinematic pistons compressing a 3x3x3 cluster of dynamic boxes against floor and side walls."
			}
			Self::StaticMazeDynamicStress => {
				"529 static obstacle pillars with 200 dynamic spheres and boxes tumbling through them."
			}
			Self::WreckingBallPyramid => {
				"80 kg wrecking ball on a BallSocket chain smashing through a multi-tier box pyramid."
			}
			Self::SpiralDominoCascade => {
				"60 dominos arranged along a curved path demonstrating sequential contact & topple propagation."
			}
			Self::DzhanibekovGyro => {
				"Zero-G T-handle spinning around its intermediate inertia axis (RK4 gyroscopic torque)."
			}
			Self::StaticMeshFloor => "Triangulated SAH BVH StaticMesh terrain with rolling spheres and boxes.",
			Self::TriggerSensors => {
				"Falling bodies passing through a trigger sensor volume, logging enter/exit events."
			}
			Self::SlicingShowcase => {
				"Click 'Slice!' repeatedly to cut boxes, cylinders, spheres, and resulting shards along rotating 3D planes."
			}
			Self::VoronoiFracture => {
				"Heavy wrecking sphere shatters a breakable wall on impact, or click 'Fracture!' to Voronoi-shatter bodies."
			}
			Self::GlassBulletFracture => {
				"High-speed CCD bullet hits a thin 6 cm glass pane and shatters it around the impact point."
			}
			Self::BuoyancyPool => {
				"Exact polyhedral buoyancy: tilted plank levels via righting torque, wood floats at 50%, stone sinks."
			}
			Self::BuoyancyRiverCurrent => {
				"Flowing river current carrying floating boxes, spheres, and convex hull shards around a pillar."
			}
			Self::ForceFieldsShowcase => {
				"Zero-G zone (left), turbulent wind tunnel (center), radial attractor & periodic occluded blast (right)."
			}
			Self::VehicleTestTrack => {
				"4-wheel Raycast/SphereSweep vehicle over speed bumps, ramp, slalom crates, seesaw bridge, and ice patch."
			}
			Self::VehicleTerrainSlope => {
				"SphereSweep suspension traversing rolling HeightfieldData hills and valleys with dynamic crates."
			}
			Self::KccStairsAndRamp => {
				"Kinematic Character Controller climbing 0.22m stairs, snapping down a 25-deg ramp, and rejecting a 60-deg steep wall."
			}
			Self::KccMovingPlatform => {
				"Kinematic Character Controller riding an oscillating & Y-rotating kinematic turntable platform with synced yaw carry."
			}
			Self::KccPushAndCorner => {
				"Kinematic Character Controller pushing 15kg dynamic crates smoothly without launching, then sliding into a V-corner."
			}
			Self::KccCrouchTunnel => {
				"Kinematic Character Controller crouching via try_set_shape under a 1.25m overhead tunnel with ceiling clearance blocking."
			}
			Self::ConvexVsMesh => {
				"484 mixed convex shapes (spheres, boxes, capsules, convex hulls) dropping onto a 2048-triangle static bowl terrain mesh."
			}
			Self::RagdollPile => {
				"16 multi-body articulated ragdolls (11 bodies, 10 cone-twist/hinge joints each) piling onto a flat floor with joint drift monitoring."
			}
		}
	}
}

fn add_ground(world: &mut PhysicsWorld, half_w: f32) {
	let _ = world.create_body(BodyDesc {
		pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
		shape: Shape::Box {
			half_extents: Vec3::new(half_w, 0.5, half_w),
		},
		body_type: BodyType::Static,
		friction: 0.6,
		restitution: 0.0,
		..Default::default()
	});
}

fn terrain_height(wx: f32, wz: f32) -> f32 {
	(wz * 0.10).cos().mul_add(0.55, (wx * 0.11).sin() * 0.85)
}

/// Loads a scene into `world`, discarding any spawned vehicle or character controller rig.
pub fn load_scene(world: &mut PhysicsWorld, kind: SceneKind) {
	let _ = load_scene_full(world, kind);
}

/// Loads a scene into `world` and returns the spawned [`RaycastVehicle`], if any.
pub fn load_scene_with_vehicle(world: &mut PhysicsWorld, kind: SceneKind) -> Option<RaycastVehicle> {
	load_scene_full(world, kind).0
}

/// Loads a scene into `world` and returns any spawned [`RaycastVehicle`] and [`KccRig`].
pub fn load_scene_full(world: &mut PhysicsWorld, kind: SceneKind) -> (Option<RaycastVehicle>, Option<KccRig>) {
	world.clear();
	let mut settings = *world.settings();
	settings.set_gyroscopic_torque(false);
	settings.set_sleeping(true);
	world.set_settings(settings);
	world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
	let mut spawned_vehicle: Option<RaycastVehicle> = None;
	let mut spawned_kcc: Option<KccRig> = None;

	match kind {
		SceneKind::HeavyChainPcg => {
			add_ground(world, 15.0);
			let Ok(anchor) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 9.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.25),
				},
				body_type: BodyType::Static,
				..Default::default()
			}) else {
				return (None, None);
			};
			let mut prev = anchor;
			let mut prev_pos = Vec3::new(0.0, 9.0, 0.0);
			for i in 1..=6 {
				let is_last = i == 6;
				let shape = if is_last {
					Shape::Sphere { radius: 0.65 }
				} else {
					Shape::Box {
						half_extents: Vec3::new(0.45, 0.15, 0.15),
					}
				};
				let x_pos = if is_last { i as f32 + 0.15 } else { i as f32 };
				let link_pos = Vec3::new(x_pos, 9.0, 0.0);
				if let Ok(link) = world.create_body(BodyDesc {
					pose: Pose::from_position(link_pos),
					shape,
					mass: if is_last { 50.0 } else { 1.0 },
					..Default::default()
				}) {
					let pivot = Vec3::new(i as f32 - 0.5, 9.0, 0.0);
					let _ = world.create_joint(
						JointDesc::ball_socket(prev, link)
							.with_anchors(pivot - prev_pos, pivot - link_pos)
							.with_collide_connected(false),
					);
					prev = link;
					prev_pos = link_pos;
				}
			}
		}
		SceneKind::JointBreakage => {
			add_ground(world, 15.0);
			let Ok(anchor) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 6.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.3),
				},
				body_type: BodyType::Static,
				..Default::default()
			}) else {
				return (None, None);
			};
			if let Ok(beam) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(1.5, 6.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.0, 0.2, 0.2),
				},
				mass: 15.0,
				..Default::default()
			}) {
				let _ = world.create_joint(
					JointDesc::fixed(anchor, beam)
						.with_anchors(Vec3::new(0.75, 0.0, 0.0), Vec3::new(-0.75, 0.0, 0.0))
						.with_collide_connected(false)
						.with_break_force(300.0, 1e10),
				);
			}
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(2.2, 8.5, 0.0)),
				shape: Shape::Sphere { radius: 0.45 },
				mass: 20.0,
				..Default::default()
			});
		}
		SceneKind::RevoluteAndPrismatic => {
			add_ground(world, 15.0);
			if let (Ok(base), Ok(arm)) = (
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-3.0, 4.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.25),
					},
					body_type: BodyType::Static,
					..Default::default()
				}),
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-1.5, 4.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(1.0, 0.15, 0.15),
					},
					..Default::default()
				}),
			) {
				let _ = world.create_joint(
					JointDesc::revolute(base, arm, Vec3::Z, Vec3::Z)
						.with_anchors(Vec3::ZERO, Vec3::new(-1.5, 0.0, 0.0))
						.with_collide_connected(false)
						.with_motor(3.0, 40.0),
				);
			}

			if let (Ok(rail), Ok(slider)) = (
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(3.0, 4.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(2.0, 0.15, 0.15),
					},
					body_type: BodyType::Static,
					..Default::default()
				}),
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(3.0, 5.2, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.4),
					},
					..Default::default()
				}),
			) {
				let _ = world.create_joint(
					JointDesc::prismatic(rail, slider, Vec3::X)
						.with_anchors(Vec3::new(0.0, 1.2, 0.0), Vec3::ZERO)
						.with_collide_connected(false)
						.with_limits(-1.5, 1.5)
						.with_motor(2.0, 30.0),
				);
			}
		}
		SceneKind::SpringAndConeTwist => {
			add_ground(world, 15.0);
			if let (Ok(top), Ok(bob)) = (
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-2.5, 7.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.25),
					},
					body_type: BodyType::Static,
					..Default::default()
				}),
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-2.5, 4.0, 0.0)),
					shape: Shape::Sphere { radius: 0.45 },
					mass: 2.0,
					..Default::default()
				}),
			) {
				let _ = world.create_joint(JointDesc::spring(top, bob, 2.0, 80.0, 3.0));
			}

			if let (Ok(top2), Ok(pend)) = (
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(2.5, 7.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.25),
					},
					body_type: BodyType::Static,
					..Default::default()
				}),
				world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(2.5, 5.0, 0.0)),
					shape: Shape::Capsule {
						radius: 0.25,
						height: 1.4,
					},
					linear_velocity: Vec3::new(4.0, 0.0, 2.0),
					..Default::default()
				}),
			) {
				let _ = world.create_joint(
					JointDesc::cone_twist(top2, pend, Vec3::NEG_Y, Vec3::NEG_Y)
						.with_anchors(Vec3::ZERO, Vec3::new(0.0, 2.0, 0.0))
						.with_swing_limit(0.6)
						.with_twist_limits(-0.4, 0.4)
						.with_collide_connected(false),
				);
			}
		}
		SceneKind::DzhanibekovGyro => {
			world.set_acceleration_field(Vec3::ZERO);
			let mut s = *world.settings();
			s.set_gyroscopic_torque(true);
			s.set_sleeping(false);
			world.set_settings(s);

			let t_shape = Shape::compound(vec![
				CompoundChild::new(
					Shape::Box {
						half_extents: Vec3::new(1.2, 0.15, 0.15),
					},
					Pose::IDENTITY,
				),
				CompoundChild::new(
					Shape::Box {
						half_extents: Vec3::new(0.15, 0.7, 0.15),
					},
					Pose::from_position(Vec3::new(0.0, 0.7, 0.0)),
				),
			]);
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 3.0, 0.0)),
				shape: t_shape,
				linear_damping: 0.0,
				angular_damping: 0.0,
				use_gyroscopic_torque: true,
				angular_velocity: Vec3::new(0.2, 12.0, 0.1),
				..Default::default()
			});
		}
		SceneKind::StaticMeshFloor => {
			let verts = vec![
				Vec3::new(-10.0, 0.0, -10.0),
				Vec3::new(10.0, 0.0, -10.0),
				Vec3::new(10.0, 0.0, 10.0),
				Vec3::new(-10.0, 0.0, 10.0),
				Vec3::new(0.0, 1.2, 0.0),
			];
			let indices = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
			if let Ok(mesh) = StaticMeshData::new(&verts, &indices) {
				let _ = world.create_body(BodyDesc {
					pose: Pose::IDENTITY,
					shape: Shape::StaticMesh(Arc::new(mesh)),
					body_type: BodyType::Static,
					..Default::default()
				});
			}
			for i in 0..6 {
				let x = (i as f32 - 2.5) * 1.4;
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(x, 4.5, 0.3)),
					shape: Shape::Sphere { radius: 0.4 },
					..Default::default()
				});
			}
		}
		SceneKind::TriggerSensors => {
			add_ground(world, 15.0);
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 1.0, 2.0),
				},
				body_type: BodyType::Static,
				is_trigger: true,
				..Default::default()
			});
			for i in 0..3 {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new((i as f32 - 1.0) * 1.0, 5.0 + i as f32, 0.0)),
					shape: Shape::Sphere { radius: 0.4 },
					locked_axes: LockAxis::NONE,
					..Default::default()
				});
			}
		}
		SceneKind::NewtonsCradle => {
			add_ground(world, 16.0);
			let r = 0.52_f32;
			let spacing = r * 2.02;
			let rope_len = 5.0_f32;
			let pivot_y = 6.8_f32;
			let count = 6_usize;
			let start_x = -0.5 * ((count - 1) as f32) * spacing;

			for i in 0..count {
				let x = (i as f32).mul_add(spacing, start_x);
				let anchor_front = world
					.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x, pivot_y, 1.4)),
						shape: Shape::Sphere { radius: 0.12 },
						body_type: BodyType::Static,
						..Default::default()
					})
					.unwrap();
				let anchor_back = world
					.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x, pivot_y, -1.4)),
						shape: Shape::Sphere { radius: 0.12 },
						body_type: BodyType::Static,
						..Default::default()
					})
					.unwrap();

				let bob_pos = if i == 0 {
					let theta = 0.72_f32;
					Vec3::new(
						rope_len.mul_add(-theta.sin(), x),
						rope_len.mul_add(-theta.cos(), pivot_y),
						0.0,
					)
				} else {
					Vec3::new(x, pivot_y - rope_len, 0.0)
				};

				let bob = world
					.create_body(BodyDesc {
						pose: Pose::from_position(bob_pos),
						shape: Shape::Sphere { radius: r },
						mass: 2.0,
						restitution: 0.995,
						friction: 0.0,
						linear_damping: 0.0,
						angular_damping: 0.0,
						..Default::default()
					})
					.unwrap();

				let dist = (bob_pos - Vec3::new(x, pivot_y, 1.4)).length();
				let _ = world.create_joint(JointDesc::distance(anchor_front, bob, dist));
				let _ = world.create_joint(JointDesc::distance(anchor_back, bob, dist));
			}
		}
		SceneKind::WreckingBallPyramid => {
			add_ground(world, 25.0);
			// 7-tier pyramid (28 boxes x 2 deep = 56 boxes)
			for z_layer in [-0.6_f32, 0.6_f32] {
				for row in 0..7 {
					let cols = 7 - row;
					let y = (row as f32).mul_add(1.02, 0.55);
					for col in 0..cols {
						let x = 0.5f32.mul_add(-((cols - 1) as f32), col as f32).mul_add(1.04, 3.0);
						let _ = world.create_body(BodyDesc {
							pose: Pose::from_position(Vec3::new(x, y, z_layer)),
							shape: Shape::Box {
								half_extents: Vec3::splat(0.48),
							},
							mass: 1.5,
							friction: 0.65,
							..Default::default()
						});
					}
				}
			}

			// Wrecking ball chain suspended above and swung into the pyramid
			let crane = world
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-1.5, 8.6, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.35),
					},
					body_type: BodyType::Static,
					..Default::default()
				})
				.unwrap();
			let mut prev = crane;
			for i in 0..5 {
				let is_ball = i == 4;
				let pos = Vec3::new(
					(i as f32 + 1.0).mul_add(-0.95, -1.5),
					(i as f32 + 1.0).mul_add(-0.95, 8.6),
					0.0,
				);
				let body = world
					.create_body(BodyDesc {
						pose: Pose::from_position(pos),
						shape: if is_ball {
							Shape::Sphere { radius: 1.05 }
						} else {
							Shape::Box {
								half_extents: Vec3::new(0.16, 0.45, 0.16),
							}
						},
						mass: if is_ball { 80.0 } else { 2.0 },
						linear_velocity: if is_ball { Vec3::new(7.5, 0.0, 0.0) } else { Vec3::ZERO },
						use_ccd: is_ball,
						..Default::default()
					})
					.unwrap();
				let mut jd = JointDesc::ball_socket(prev, body);
				jd.local_anchor_a = Vec3::new(0.0, -0.5, 0.0);
				jd.local_anchor_b = Vec3::new(0.0, 0.5, 0.0);
				let _ = world.create_joint(jd);
				prev = body;
			}
		}
		SceneKind::SpiralDominoCascade => {
			add_ground(world, 28.0);
			let count = 60_usize;
			for i in 0..count {
				let t = (i as f32) * 0.22;
				let radius = t.mul_add(0.55, 2.2);
				let x = radius * t.cos();
				let z = radius * t.sin();
				let tangent = Vec3::new(
					0.55f32.mul_add(t.cos(), -(radius * t.sin())),
					0.0,
					0.55f32.mul_add(t.sin(), radius * t.cos()),
				)
				.normalize_or_zero();
				let yaw = tangent.x.atan2(tangent.z);
				let mut rot = Quat::from_rotation_y(yaw);
				if i == 0 {
					// Tip the first domino forward along the spiral tangent
					rot = rot * Quat::from_rotation_x(0.42);
				}
				let _ = world.create_body(BodyDesc {
					pose: Pose::new(Vec3::new(x, 0.92, z), rot),
					shape: Shape::Box {
						half_extents: Vec3::new(0.42, 0.90, 0.11),
					},
					mass: 1.0,
					friction: 0.45,
					restitution: 0.15,
					..Default::default()
				});
			}
		}
		SceneKind::SlicingShowcase => {
			add_ground(world, 18.0);
			// Central large sliceable cube.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.1, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(1.0),
				},
				mass: 8.0,
				friction: 0.55,
				..Default::default()
			});
			// Mini 3-box tower beside it.
			for i in 0..3 {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-2.8, (i as f32).mul_add(1.02, 0.55), 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					mass: 2.0,
					friction: 0.55,
					..Default::default()
				});
			}
			// Cylinder and Sphere on the right side.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(2.8, 1.0, -0.6)),
				shape: Shape::Cylinder {
					radius: 0.65,
					half_height: 0.95,
				},
				mass: 4.0,
				friction: 0.5,
				..Default::default()
			});
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(2.8, 0.85, 1.4)),
				shape: Shape::Sphere { radius: 0.75 },
				mass: 3.0,
				friction: 0.45,
				..Default::default()
			});
		}
		SceneKind::VoronoiFracture => {
			add_ground(world, 20.0);
			// Central breakable wall.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.2, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.4, 1.2, 1.4),
				},
				mass: 12.0,
				friction: 0.6,
				..Default::default()
			});
			// Flanking pillars.
			for z in [-2.2_f32, 2.2] {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 1.0, z)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.45, 1.0, 0.45),
					},
					mass: 6.0,
					friction: 0.6,
					..Default::default()
				});
			}
			// Heavy wrecking sphere launched at the wall.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-5.5, 1.4, 0.0)),
				shape: Shape::Sphere { radius: 0.55 },
				mass: 25.0,
				linear_velocity: Vec3::new(22.0, 0.0, 0.0),
				gravity_scale: 0.0,
				use_ccd: true,
				..Default::default()
			});
		}
		SceneKind::GlassBulletFracture => {
			add_ground(world, 20.0);
			// Thin upright glass pane (6 cm thick).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.25, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.03, 1.25, 1.6),
				},
				mass: 15.0,
				friction: 0.4,
				restitution: 0.1,
				..Default::default()
			});
			// High-speed CCD bullet aimed at the glass pane.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-6.0, 1.45, 0.25)),
				shape: Shape::Sphere { radius: 0.08 },
				mass: 0.5,
				linear_velocity: Vec3::new(90.0, 0.0, 0.0),
				gravity_scale: 0.0,
				use_ccd: true,
				..Default::default()
			});
		}
		SceneKind::BuoyancyPool => {
			// Basin floor at y = -4.5 so heavy bodies can sink and settle visibly.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -4.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(14.0, 0.5, 14.0),
				},
				body_type: BodyType::Static,
				friction: 0.6,
				..Default::default()
			});
			// Translucent trigger volume visualizing the water pool (y in [-4.0, 0.0]).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(10.0, 2.0, 10.0),
				},
				body_type: BodyType::Static,
				is_trigger: true,
				..Default::default()
			});
			// Tilted long wood plank (volume = 2.0 m^3, mass = 1000 kg -> 50% submerged, levels out).
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(0.0, 0.4, 0.0), Quat::from_rotation_z(FRAC_PI_4 * 0.75)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 0.25, 0.5),
				},
				mass: 1000.0,
				..Default::default()
			});
			// Light wood cube (volume = 1.0 m^3, mass = 350 kg -> floats high).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-3.5, 1.5, -1.5)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 350.0,
				..Default::default()
			});
			// Floating sphere (r = 0.6, V ≈ 0.905 m^3, mass = 450 kg).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(3.5, 1.8, -1.2)),
				shape: Shape::Sphere { radius: 0.6 },
				mass: 450.0,
				..Default::default()
			});
			// Heavy stone cube (volume = 1.0 m^3, mass = 2500 kg -> sinks to basin floor).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-2.8, 1.2, 2.5)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.5),
				},
				mass: 2500.0,
				..Default::default()
			});
			// Compound buoy (two floats connected by a bar).
			let buoy = Shape::compound(vec![
				CompoundChild::new(
					Shape::Sphere { radius: 0.45 },
					Pose::from_position(Vec3::new(-0.9, 0.0, 0.0)),
				),
				CompoundChild::new(
					Shape::Sphere { radius: 0.45 },
					Pose::from_position(Vec3::new(0.9, 0.0, 0.0)),
				),
				CompoundChild::new(
					Shape::Box {
						half_extents: Vec3::new(0.9, 0.12, 0.12),
					},
					Pose::IDENTITY,
				),
			]);
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(3.0, 1.0, 2.5), Quat::from_rotation_x(0.35)),
				shape: buoy,
				mass: 420.0,
				..Default::default()
			});
		}
		SceneKind::BuoyancyRiverCurrent => {
			// Riverbed.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -3.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(18.0, 0.5, 8.0),
				},
				body_type: BodyType::Static,
				friction: 0.5,
				..Default::default()
			});
			// Water trigger volume (y in [-3.0, 0.0]).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, -1.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(14.0, 1.5, 6.0),
				},
				body_type: BodyType::Static,
				is_trigger: true,
				..Default::default()
			});
			// Static bridge pillar in the middle of the river.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(1.5, -1.0, 0.0)),
				shape: Shape::Cylinder {
					radius: 0.85,
					half_height: 2.2,
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			// Floating logs, crates, and a convex-hull shard upstream (negative X).
			for (i, z) in [-2.0_f32, -0.3, 1.8].iter().enumerate() {
				let _ = world.create_body(BodyDesc {
					pose: Pose::new(
						Vec3::new((i as f32).mul_add(1.4, -9.0), 0.5, *z),
						Quat::from_rotation_y(0.3 * i as f32),
					),
					shape: Shape::Box {
						half_extents: Vec3::new(0.6, 0.35, 0.45),
					},
					mass: 320.0,
					..Default::default()
				});
			}
			let shard_hull = Shape::convex_hull(vec![
				Vec3::new(-0.6, -0.4, -0.5),
				Vec3::new(0.7, -0.4, -0.3),
				Vec3::new(0.4, -0.4, 0.6),
				Vec3::new(-0.5, -0.4, 0.5),
				Vec3::new(0.0, 0.7, 0.0),
			]);
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-7.5, 0.6, 0.4)),
				shape: shard_hull,
				mass: 220.0,
				..Default::default()
			});
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-10.5, 0.8, 0.1)),
				shape: Shape::Sphere { radius: 0.55 },
				mass: 300.0,
				..Default::default()
			});
		}
		SceneKind::ForceFieldsShowcase => {
			add_ground(world, 24.0);
			// Zone 1 (Left, x = -12): Zero-G trigger marker + floating boxes.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-12.0, 2.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.5, 2.5, 2.5),
				},
				body_type: BodyType::Static,
				is_trigger: true,
				..Default::default()
			});
			for i in 0..3 {
				let _ = world.create_body(BodyDesc {
					pose: Pose::new(
						Vec3::new((i as f32).mul_add(0.8, -12.8), (i as f32).mul_add(0.9, 1.4), 0.0),
						Quat::from_rotation_z(0.2 * i as f32),
					),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.35),
					},
					mass: 1.5,
					angular_velocity: Vec3::new(0.3, 0.5, 0.2),
					..Default::default()
				});
			}

			// Zone 2 (Center, x = 0): Wind tunnel trigger marker + catcher wall + light boxes.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.5, 2.0, 2.5),
				},
				body_type: BodyType::Static,
				is_trigger: true,
				..Default::default()
			});
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.5, 2.8)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.5, 1.5, 0.2),
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			for i in 0..4 {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new((i as f32 - 1.5) * 0.7, (i as f32).mul_add(0.6, 0.5), -1.5)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.28),
					},
					mass: 0.6,
					..Default::default()
				});
			}

			// Zone 3 (Right, x = +12): Static cover wall + target boxes + orbiting sphere for radial attractor & blast.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(10.5, 1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.25, 1.0, 1.6),
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			// Shielded box behind wall (x = 9.2) and exposed boxes in front (x = 13.2).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(9.2, 0.45, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.4),
				},
				mass: 2.0,
				..Default::default()
			});
			for i in 0..3 {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(13.2, (i as f32).mul_add(0.85, 0.45), 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.4),
					},
					mass: 2.0,
					..Default::default()
				});
			}
			// Orbiting sphere near radial attractor center (12.0, 3.5, 0.0).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(12.0, 3.5, 2.2)),
				shape: Shape::Sphere { radius: 0.35 },
				mass: 1.0,
				linear_velocity: Vec3::new(3.5, 0.0, 0.0),
				gravity_scale: 0.0,
				..Default::default()
			});
		}
		SceneKind::VehicleTestTrack => {
			// Large tarmac floor (y = 0 surface).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(25.0, -0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(90.0, 0.5, 90.0),
				},
				body_type: BodyType::Static,
				friction: 0.85,
				restitution: 0.0,
				..Default::default()
			});

			// Vehicle chassis.
			if let Ok(chassis) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 0.35, 0.9),
				},
				mass: 1300.0,
				friction: 0.4,
				linear_damping: 0.02,
				angular_damping: 0.05,
				..Default::default()
			}) {
				spawned_vehicle = RaycastVehicle::new(RaycastVehicleDesc::four_wheel_car(chassis)).ok();
			}

			// 5 speed bumps along x = 12..28.
			for (i, bx) in [12.0_f32, 16.0, 20.0, 24.0, 28.0].into_iter().enumerate() {
				let h = (i as f32).mul_add(0.012, 0.11);
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(bx, h * 0.5, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.28, h * 0.5, 3.2),
					},
					body_type: BodyType::Static,
					friction: 0.85,
					..Default::default()
				});
			}

			// Launch ramp at x = 42, z = 0 (~13 deg around Z).
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(42.0, 0.55, 0.0), Quat::from_rotation_z(0.225)),
				shape: Shape::Box {
					half_extents: Vec3::new(3.2, 0.2, 2.8),
				},
				body_type: BodyType::Static,
				friction: 0.85,
				..Default::default()
			});

			// Dynamic slalom crates along x = 58..74.
			for i in 0..5 {
				let x = (i as f32).mul_add(4.0, 58.0);
				let z = if i % 2 == 0 { -2.4 } else { 2.4 };
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(x, 0.45, z)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.45),
					},
					mass: 12.0,
					friction: 0.55,
					..Default::default()
				});
			}

			// Dynamic seesaw plank bridge at (20, y, 9.0) testing 3rd-law reaction on dynamic ground.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(20.0, 0.25, 9.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(0.4, 0.25, 2.2),
				},
				body_type: BodyType::Static,
				friction: 0.7,
				..Default::default()
			});
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(20.0, 0.65, 9.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(5.5, 0.15, 2.0),
				},
				mass: 450.0,
				friction: 0.85,
				..Default::default()
			});

			// Low-friction ice patch at (22, 0, -9.0).
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(22.0, 0.02, -9.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(12.0, 0.02, 5.5),
				},
				body_type: BodyType::Static,
				friction: 0.06,
				..Default::default()
			});
		}
		SceneKind::VehicleTerrainSlope => {
			let nx = 25_usize;
			let nz = 25_usize;
			let cell = 3.0_f32;
			let mut heights = Vec::with_capacity(nx * nz);
			let half_span = ((nx - 1) as f32) * cell * 0.5;
			for iz in 0..nz {
				let wz = (iz as f32).mul_add(cell, -half_span);
				for ix in 0..nx {
					let wx = (ix as f32).mul_add(cell, -half_span);
					heights.push(terrain_height(wx, wz));
				}
			}
			let hf = HeightfieldData::new(nx, nz, cell, heights, true);
			let _ = world.create_body(BodyDesc {
				pose: Pose::IDENTITY,
				shape: Shape::Heightfield(Arc::new(hf)),
				body_type: BodyType::Static,
				friction: 0.8,
				..Default::default()
			});

			let spawn_x = -18.0_f32;
			let spawn_z = 0.0_f32;
			let spawn_h = terrain_height(spawn_x, spawn_z);
			if let Ok(chassis) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(spawn_x, spawn_h + 1.2, spawn_z)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 0.35, 0.9),
				},
				mass: 1300.0,
				friction: 0.4,
				linear_damping: 0.02,
				angular_damping: 0.05,
				..Default::default()
			}) && let Ok(mut veh) = RaycastVehicle::new(RaycastVehicleDesc::four_wheel_car(chassis))
			{
				veh.set_wheel_cast_mode(WheelCastMode::SphereSweep);
				spawned_vehicle = Some(veh);
			}

			for (wx, wz) in [(-4.0_f32, -2.5_f32), (6.0, 3.0), (14.0, -3.5), (20.0, 2.0)] {
				let h = terrain_height(wx, wz);
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(wx, h + 0.55, wz)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.42),
					},
					mass: 10.0,
					friction: 0.55,
					..Default::default()
				});
			}
		}
		SceneKind::KccStairsAndRamp => {
			add_ground(world, 22.0);
			let step_h = 0.22_f32;
			let step_d = 0.50_f32;
			for i in 0..6 {
				let top_y = (i + 1) as f32 * step_h;
				let cx = -4.0 + (i as f32).mul_add(step_d, step_d * 0.5);
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(cx, top_y * 0.5, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(step_d * 0.5, top_y * 0.5, 1.4),
					},
					body_type: BodyType::Static,
					..Default::default()
				});
			}
			let landing_top = 6.0 * step_h;
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.5, landing_top * 0.5, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(1.5, landing_top * 0.5, 1.4),
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			let ramp_rot = Quat::from_rotation_z(-25.0_f32.to_radians());
			let ramp_half_len = 1.75_f32;
			let ramp_thick = 0.16_f32;
			let ramp_center = Vec3::new(2.0, landing_top, 0.0) - (ramp_rot * Vec3::new(-ramp_half_len, ramp_thick, 0.0));
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(ramp_center, ramp_rot),
				shape: Shape::Box {
					half_extents: Vec3::new(ramp_half_len, ramp_thick, 1.4),
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			// 60 deg steep wall beside stairs at z = -3.4.
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(-1.5, 1.2, -3.4), Quat::from_rotation_z(60.0_f32.to_radians())),
				shape: Shape::Box {
					half_extents: Vec3::new(1.8, 0.18, 1.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			});

			if let Ok(char_body) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-5.4, 0.865, 0.0)),
				shape: Shape::Capsule {
					radius: 0.35,
					height: 1.0,
				},
				body_type: BodyType::Kinematic,
				..Default::default()
			}) && let Ok(controller) =
				KinematicCharacterController::from_body(world, char_body, CharacterControllerConfig::default())
			{
				spawned_kcc = Some(KccRig {
					controller,
					platform_body: None,
					vy: 0.0,
					crouched: false,
					sim_time: 0.0,
				});
			}
		}
		SceneKind::KccMovingPlatform => {
			add_ground(world, 20.0);
			let platform_body = world
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.42, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(2.0, 0.18, 2.0),
					},
					body_type: BodyType::Kinematic,
					..Default::default()
				})
				.ok();
			if let Ok(char_body) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.9, 1.47, 0.45)),
				shape: Shape::Capsule {
					radius: 0.35,
					height: 1.0,
				},
				body_type: BodyType::Kinematic,
				..Default::default()
			}) && let Ok(controller) =
				KinematicCharacterController::from_body(world, char_body, CharacterControllerConfig::default())
			{
				spawned_kcc = Some(KccRig {
					controller,
					platform_body,
					vy: 0.0,
					crouched: false,
					sim_time: 0.0,
				});
			}
		}
		SceneKind::KccPushAndCorner => {
			add_ground(world, 22.0);
			for pos in [
				Vec3::new(-1.0, 0.45, 0.0),
				Vec3::new(0.2, 0.45, 0.0),
				Vec3::new(0.2, 0.45, -1.0),
				Vec3::new(0.2, 0.45, 1.0),
			] {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(pos),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.45),
					},
					body_type: BodyType::Dynamic,
					mass: 15.0,
					friction: 0.42,
					..Default::default()
				});
			}
			// Converging V-corner at x ~ +6.5.
			let angle = 25.0_f32.to_radians();
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(5.0, 1.4, -2.1), Quat::from_rotation_y(-angle)),
				shape: Shape::Box {
					half_extents: Vec3::new(3.2, 1.4, 0.25),
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(Vec3::new(5.0, 1.4, 2.1), Quat::from_rotation_y(angle)),
				shape: Shape::Box {
					half_extents: Vec3::new(3.2, 1.4, 0.25),
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			if let Ok(char_body) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-3.2, 0.865, 0.0)),
				shape: Shape::Capsule {
					radius: 0.35,
					height: 1.0,
				},
				body_type: BodyType::Kinematic,
				..Default::default()
			}) && let Ok(controller) =
				KinematicCharacterController::from_body(world, char_body, CharacterControllerConfig::default())
			{
				spawned_kcc = Some(KccRig {
					controller,
					platform_body: None,
					vy: 0.0,
					crouched: false,
					sim_time: 0.0,
				});
			}
		}
		SceneKind::KccCrouchTunnel => {
			add_ground(world, 20.0);
			// Low overhead slab (bottom clearance = 1.25m) on 4 corner pillars.
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.50, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(2.0, 0.25, 2.0),
				},
				body_type: BodyType::Static,
				..Default::default()
			});
			for x_off in [-1.75_f32, 1.75_f32] {
				for z_off in [-1.75_f32, 1.75_f32] {
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x_off, 0.625, z_off)),
						shape: Shape::Box {
							half_extents: Vec3::new(0.20, 0.625, 0.20),
						},
						body_type: BodyType::Static,
						..Default::default()
					});
				}
			}
			if let Ok(char_body) = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-4.2, 0.865, 0.0)),
				shape: Shape::Capsule {
					radius: 0.35,
					height: 1.0,
				},
				body_type: BodyType::Kinematic,
				..Default::default()
			}) && let Ok(controller) =
				KinematicCharacterController::from_body(world, char_body, CharacterControllerConfig::default())
			{
				spawned_kcc = Some(KccRig {
					controller,
					platform_body: None,
					vy: 0.0,
					crouched: false,
					sim_time: 0.0,
				});
			}
		}
		SceneKind::MassRatioStack100to1 => {
			add_ground(world, 20.0);
			// Left stack: 1 kg base box supporting 100 kg box
			for (y, mass) in [(0.5_f32, 1.0_f32), (1.5_f32, 100.0_f32)] {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-2.5, y, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.8, 0.5, 0.8),
					},
					mass,
					friction: 0.6,
					restitution: 0.0,
					..Default::default()
				});
			}
			// Right stack: 1 : 10 : 100
			for (y, mass) in [(0.5_f32, 1.0_f32), (1.5_f32, 10.0_f32), (2.5_f32, 100.0_f32)] {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(2.5, y, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.8, 0.5, 0.8),
					},
					mass,
					friction: 0.6,
					restitution: 0.0,
					..Default::default()
				});
			}
		}
		SceneKind::Pyramid15x15 => {
			add_ground(world, 30.0);
			for row in 0..15_usize {
				let cols = 15 - row;
				let y = 0.5 + row as f32;
				for col in 0..cols {
					let x = (col as f32 - 0.5 * (cols - 1) as f32) * 1.04;
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x, y, 0.0)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.5),
						},
						mass: 1.0,
						friction: 0.6,
						restitution: 0.0,
						..Default::default()
					});
				}
			}
		}
		SceneKind::TallTower25 => {
			add_ground(world, 20.0);
			for i in 0..25_usize {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 0.5 + i as f32, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					mass: 1.0,
					friction: 0.6,
					restitution: 0.0,
					..Default::default()
				});
			}
		}
		SceneKind::FrictionRampSweep => {
			add_ground(world, 35.0);
			let ramp_angle = -22.0_f32.to_radians();
			let ramp_rot = Quat::from_rotation_z(ramp_angle);
			let ramp_center = Vec3::new(0.0, 3.0, 0.0);
			let _ = world.create_body(BodyDesc {
				pose: Pose::new(ramp_center, ramp_rot),
				shape: Shape::Box {
					half_extents: Vec3::new(8.0, 0.25, 11.0),
				},
				body_type: BodyType::Static,
				friction: 1.0,
				restitution: 0.0,
				..Default::default()
			});
			for i in 0..10_usize {
				let local_pos = Vec3::new(-6.0, 0.605, (i as f32 - 4.5) * 2.0);
				let world_pos = ramp_center + ramp_rot * local_pos;
				let _ = world.create_body(BodyDesc {
					pose: Pose::new(world_pos, ramp_rot),
					shape: Shape::Box {
						half_extents: Vec3::new(0.5, 0.35, 0.5),
					},
					mass: 1.0,
					friction: (i as f32) * 0.1,
					restitution: 0.0,
					..Default::default()
				});
			}
		}
		SceneKind::DynamicRain2000 => {
			add_ground(world, 40.0);
			for (pos, he) in [
				(Vec3::new(-16.5, 2.5, 0.0), Vec3::new(0.5, 3.0, 17.0)),
				(Vec3::new(16.5, 2.5, 0.0), Vec3::new(0.5, 3.0, 17.0)),
				(Vec3::new(0.0, 2.5, -16.5), Vec3::new(17.0, 3.0, 0.5)),
				(Vec3::new(0.0, 2.5, 16.5), Vec3::new(17.0, 3.0, 0.5)),
			] {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(pos),
					shape: Shape::Box { half_extents: he },
					body_type: BodyType::Static,
					friction: 0.6,
					restitution: 0.0,
					..Default::default()
				});
			}
			for y in 0..20_usize {
				for z in 0..10_usize {
					for x in 0..10_usize {
						let px = (x as f32 - 4.5) * 1.4;
						let pz = (z as f32 - 4.5) * 1.4;
						let py = (y as f32).mul_add(1.35, 2.0);
						let shape = if (x + y + z).is_multiple_of(2) {
							Shape::Box {
								half_extents: Vec3::splat(0.4),
							}
						} else {
							Shape::Sphere { radius: 0.4 }
						};
						let _ = world.create_body(BodyDesc {
							pose: Pose::from_position(Vec3::new(px, py, pz)),
							shape,
							mass: 1.0,
							friction: 0.5,
							restitution: 0.1,
							..Default::default()
						});
					}
				}
			}
		}
		SceneKind::ThinWallCcdMatrix => {
			world.set_acceleration_field(Vec3::ZERO);
			let thicknesses = [0.02_f32, 0.05, 0.10, 0.20];
			let speeds = [50.0_f32, 150.0, 400.0, 800.0];
			for (iz, &thick) in thicknesses.iter().enumerate() {
				let z = (iz as f32 - 1.5) * 3.0;
				for (iy, &speed) in speeds.iter().enumerate() {
					let y = (iy as f32).mul_add(1.8, 1.0);
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(6.0, y, z)),
						shape: Shape::Box {
							half_extents: Vec3::new(thick * 0.5, 0.75, 1.1),
						},
						body_type: BodyType::Static,
						friction: 0.2,
						restitution: 0.5,
						..Default::default()
					});
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(-14.0, y, z)),
						shape: Shape::Box {
							half_extents: Vec3::new(0.2, 0.75, 1.1),
						},
						body_type: BodyType::Static,
						friction: 0.2,
						restitution: 0.2,
						..Default::default()
					});
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(-6.0, y, z)),
						shape: Shape::Sphere { radius: 0.2 },
						mass: 1.0,
						use_ccd: true,
						friction: 0.2,
						restitution: 0.6,
						linear_velocity: Vec3::new(speed, 0.0, 0.0),
						..Default::default()
					});
				}
			}
		}
		SceneKind::KinematicPlatformCarry => {
			add_ground(world, 25.0);
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 1.0, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(3.5, 0.25, 2.5),
				},
				body_type: BodyType::Kinematic,
				friction: 0.8,
				restitution: 0.0,
				..Default::default()
			});
			for ix in -1..=1_i32 {
				for iz in -1..=1_i32 {
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(ix as f32 * 1.2, 1.66, iz as f32 * 1.1)),
						shape: Shape::Box {
							half_extents: Vec3::splat(0.4),
						},
						mass: 1.0,
						friction: 0.8,
						restitution: 0.0,
						..Default::default()
					});
				}
			}
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.47, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.4),
				},
				mass: 1.0,
				friction: 0.8,
				restitution: 0.0,
				..Default::default()
			});
		}
		SceneKind::KinematicSweeperFan => {
			add_ground(world, 25.0);
			let _ = world.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.55, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::new(5.0, 0.4, 0.25),
				},
				body_type: BodyType::Kinematic,
				friction: 0.4,
				restitution: 0.2,
				..Default::default()
			});
			let per_ring = 24_usize;
			for (ring_idx, &radius) in [2.2_f32, 3.8_f32].iter().enumerate() {
				for i in 0..per_ring {
					let angle = (i as f32) * (std::f32::consts::TAU / per_ring as f32);
					let x = radius * angle.cos();
					let z = radius * angle.sin();
					let shape = if (i + ring_idx).is_multiple_of(2) {
						Shape::Box {
							half_extents: Vec3::splat(0.38),
						}
					} else {
						Shape::Sphere { radius: 0.38 }
					};
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(x, 0.45, z)),
						shape,
						mass: 1.0,
						friction: 0.5,
						restitution: 0.2,
						..Default::default()
					});
				}
			}
		}
		SceneKind::KinematicCrusher => {
			add_ground(world, 20.0);
			for z in [-2.5_f32, 2.5_f32] {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(0.0, 2.0, z)),
					shape: Shape::Box {
						half_extents: Vec3::new(7.0, 2.0, 0.3),
					},
					body_type: BodyType::Static,
					friction: 0.4,
					restitution: 0.0,
					..Default::default()
				});
			}
			for x in [-5.0_f32, 5.0_f32] {
				let _ = world.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(x, 1.8, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::new(0.4, 1.8, 2.2),
					},
					body_type: BodyType::Kinematic,
					friction: 0.5,
					restitution: 0.0,
					..Default::default()
				});
			}
			for iy in 0..3_usize {
				for iz in -1..=1_i32 {
					for ix in -1..=1_i32 {
						let _ = world.create_body(BodyDesc {
							pose: Pose::from_position(Vec3::new(
								ix as f32 * 1.05,
								(iy as f32).mul_add(1.05, 0.5),
								iz as f32 * 1.05,
							)),
							shape: Shape::Box {
								half_extents: Vec3::splat(0.45),
							},
							mass: 1.0,
							friction: 0.5,
							restitution: 0.0,
							..Default::default()
						});
					}
				}
			}
		}
		SceneKind::StaticMazeDynamicStress => {
			add_ground(world, 40.0);
			for ix in -11..=11_i32 {
				for iz in -11..=11_i32 {
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(ix as f32 * 2.6, 1.0, iz as f32 * 2.6)),
						shape: Shape::Box {
							half_extents: Vec3::new(0.45, 1.0, 0.45),
						},
						body_type: BodyType::Static,
						friction: 0.5,
						restitution: 0.1,
						..Default::default()
					});
				}
			}
			for y in 0..2_usize {
				for z in 0..10_usize {
					for x in 0..10_usize {
						let px = (x as f32 - 4.5).mul_add(2.6, 1.3);
						let pz = (z as f32 - 4.5).mul_add(2.6, 1.3);
						let py = (y as f32).mul_add(1.5, 3.5);
						let vx = ((x % 3) as f32 - 1.0) * 2.0;
						let vz = ((z % 3) as f32 - 1.0) * 2.0;
						let shape = if (x + y + z).is_multiple_of(2) {
							Shape::Sphere { radius: 0.4 }
						} else {
							Shape::Box {
								half_extents: Vec3::splat(0.38),
							}
						};
						let _ = world.create_body(BodyDesc {
							pose: Pose::from_position(Vec3::new(px, py, pz)),
							shape,
							mass: 1.0,
							friction: 0.4,
							restitution: 0.2,
							linear_velocity: Vec3::new(vx, 0.0, vz),
							..Default::default()
						});
					}
				}
			}
		}
		SceneKind::ConvexVsMesh => {
			const GRID: usize = 32;
			const HALF_SIZE: f32 = 24.0;
			let mut verts = Vec::with_capacity((GRID + 1) * (GRID + 1));
			for iz in 0..=GRID {
				let tz = iz as f32 / GRID as f32;
				let z = (tz * 2.0 - 1.0) * HALF_SIZE;
				for ix in 0..=GRID {
					let tx = ix as f32 / GRID as f32;
					let x = (tx * 2.0 - 1.0) * HALF_SIZE;
					let r2 = x * x + z * z;
					let bowl = 0.018 * r2;
					let hills = 0.8 * (x * 0.25).sin() * (z * 0.25).cos();
					verts.push(Vec3::new(x, bowl + hills, z));
				}
			}
			let mut indices = Vec::with_capacity(GRID * GRID * 6);
			let stride = (GRID + 1) as u32;
			for iz in 0..GRID as u32 {
				for ix in 0..GRID as u32 {
					let i0 = iz * stride + ix;
					let i1 = i0 + 1;
					let i2 = i0 + stride;
					let i3 = i2 + 1;
					indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
				}
			}
			if let Ok(mesh) = StaticMeshData::new(&verts, &indices) {
				let _ = world.create_body(BodyDesc {
					pose: Pose::IDENTITY,
					shape: Shape::StaticMesh(Arc::new(mesh)),
					body_type: BodyType::Static,
					friction: 0.5,
					restitution: 0.1,
					..Default::default()
				});
			}

			let hull_shape = Shape::convex_hull(vec![
				Vec3::new(0.0, 0.55, 0.0),
				Vec3::new(0.0, -0.55, 0.0),
				Vec3::new(0.48, 0.12, 0.0),
				Vec3::new(-0.48, 0.12, 0.0),
				Vec3::new(0.0, 0.12, 0.48),
				Vec3::new(0.0, 0.12, -0.48),
				Vec3::new(0.34, -0.18, 0.34),
				Vec3::new(-0.34, -0.18, 0.34),
				Vec3::new(0.34, -0.18, -0.34),
				Vec3::new(-0.34, -0.18, -0.34),
			]);
			let box_shape = Shape::Box {
				half_extents: Vec3::splat(0.38),
			};
			let sphere_shape = Shape::Sphere { radius: 0.42 };
			let capsule_shape = Shape::Capsule {
				radius: 0.28,
				height: 0.55,
			};

			for iz in 0..22_usize {
				for ix in 0..22_usize {
					let idx = iz * 22 + ix;
					let px = (ix as f32 - 10.5) * 1.45;
					let pz = (iz as f32 - 10.5) * 1.45;
					let py = (idx % 5) as f32 * 1.15 + 6.0;
					let shape = match idx % 4 {
						0 => sphere_shape.clone(),
						1 => box_shape.clone(),
						2 => capsule_shape.clone(),
						_ => hull_shape.clone(),
					};
					let _ = world.create_body(BodyDesc {
						pose: Pose::from_position(Vec3::new(px, py, pz)),
						shape,
						mass: 1.0,
						friction: 0.45,
						restitution: 0.1,
						..Default::default()
					});
				}
			}
		}
		SceneKind::RagdollPile => {
			add_ground(world, 25.0);
			let pelvis_shape = Shape::Box {
				half_extents: Vec3::new(0.18, 0.10, 0.12),
			};
			let torso_shape = Shape::Box {
				half_extents: Vec3::new(0.20, 0.24, 0.13),
			};
			let head_shape = Shape::Sphere { radius: 0.14 };
			let upper_arm_shape = Shape::Capsule {
				radius: 0.065,
				height: 0.22,
			};
			let lower_arm_shape = Shape::Capsule {
				radius: 0.055,
				height: 0.22,
			};
			let upper_leg_shape = Shape::Capsule {
				radius: 0.085,
				height: 0.28,
			};
			let lower_leg_shape = Shape::Capsule {
				radius: 0.070,
				height: 0.28,
			};

			// 16 ragdolls arranged in a 2x2x4 pile.
			for layer in 0..4_usize {
				for gz in 0..2_usize {
					for gx in 0..2_usize {
						let idx = layer * 4 + gz * 2 + gx;
						let yaw = (idx as f32) * 0.95;
						let rot = Quat::from_rotation_y(yaw);
						let jitter_x = ((idx % 3) as f32 - 1.0) * 0.12;
						let jitter_z = (((idx / 2) % 3) as f32 - 1.0) * 0.12;
						let base = Vec3::new(
							(gx as f32 - 0.5) * 1.15 + jitter_x,
							layer as f32 * 2.15 + 0.5,
							(gz as f32 - 0.5) * 1.15 + jitter_z,
						);
						let spawn = |w: &mut PhysicsWorld, offset: Vec3, shape: Shape, mass: f32| {
							w.create_body(BodyDesc {
								pose: Pose::new(base + rot * offset, rot),
								shape,
								mass,
								friction: 0.55,
								restitution: 0.05,
								linear_damping: 0.1,
								angular_damping: 0.4,
								..Default::default()
							})
						};

						let (Ok(pelvis), Ok(torso), Ok(head)) = (
							spawn(world, Vec3::new(0.0, 1.00, 0.0), pelvis_shape.clone(), 10.0),
							spawn(world, Vec3::new(0.0, 1.38, 0.0), torso_shape.clone(), 18.0),
							spawn(world, Vec3::new(0.0, 1.80, 0.0), head_shape.clone(), 5.0),
						) else {
							continue;
						};

						// Spine (pelvis -> torso) at local (0, 1.12, 0)
						let _ = world.create_joint(
							JointDesc::cone_twist(pelvis, torso, Vec3::Y, Vec3::Y)
								.with_anchors(Vec3::new(0.0, 0.12, 0.0), Vec3::new(0.0, -0.26, 0.0))
								.with_swing_limit(0.45)
								.with_twist_limits(-0.35, 0.35)
								.with_collide_connected(false),
						);
						// Neck (torso -> head) at local (0, 1.64, 0)
						let _ = world.create_joint(
							JointDesc::cone_twist(torso, head, Vec3::Y, Vec3::Y)
								.with_anchors(Vec3::new(0.0, 0.26, 0.0), Vec3::new(0.0, -0.16, 0.0))
								.with_swing_limit(0.55)
								.with_twist_limits(-0.6, 0.6)
								.with_collide_connected(false),
						);

						for side in [-1.0_f32, 1.0_f32] {
							if let (Ok(u_arm), Ok(l_arm)) = (
								spawn(world, Vec3::new(side * 0.32, 1.44, 0.0), upper_arm_shape.clone(), 2.5),
								spawn(world, Vec3::new(side * 0.32, 1.08, 0.0), lower_arm_shape.clone(), 1.5),
							) {
								// Shoulder (torso -> upper_arm) at local (side * 0.22, 1.56, 0.0)
								let _ = world.create_joint(
									JointDesc::cone_twist(torso, u_arm, Vec3::NEG_Y, Vec3::NEG_Y)
										.with_anchors(
											Vec3::new(side * 0.22, 0.18, 0.0),
											Vec3::new(-side * 0.10, 0.12, 0.0),
										)
										.with_swing_limit(1.1)
										.with_twist_limits(-0.6, 0.6)
										.with_collide_connected(false),
								);
								// Elbow (upper_arm -> lower_arm) at local (side * 0.32, 1.26, 0.0)
								let _ = world.create_joint(
									JointDesc::revolute(u_arm, l_arm, Vec3::X, Vec3::X)
										.with_anchors(Vec3::new(0.0, -0.18, 0.0), Vec3::new(0.0, 0.18, 0.0))
										.with_limits(0.0, 2.1)
										.with_motor(0.0, 1.5)
										.with_collide_connected(false),
								);
							}

							if let (Ok(u_leg), Ok(l_leg)) = (
								spawn(world, Vec3::new(side * 0.12, 0.68, 0.0), upper_leg_shape.clone(), 6.0),
								spawn(world, Vec3::new(side * 0.12, 0.26, 0.0), lower_leg_shape.clone(), 4.0),
							) {
								// Hip (pelvis -> upper_leg) at local (side * 0.12, 0.90, 0.0)
								let _ = world.create_joint(
									JointDesc::cone_twist(pelvis, u_leg, Vec3::NEG_Y, Vec3::NEG_Y)
										.with_anchors(
											Vec3::new(side * 0.12, -0.10, 0.0),
											Vec3::new(0.0, 0.22, 0.0),
										)
										.with_swing_limit(0.85)
										.with_twist_limits(-0.4, 0.4)
										.with_collide_connected(false),
								);
								// Knee (upper_leg -> lower_leg) at local (side * 0.12, 0.47, 0.0)
								let _ = world.create_joint(
									JointDesc::revolute(u_leg, l_leg, Vec3::X, Vec3::X)
										.with_anchors(Vec3::new(0.0, -0.21, 0.0), Vec3::new(0.0, 0.21, 0.0))
										.with_limits(-2.1, 0.0)
										.with_motor(0.0, 2.0)
										.with_collide_connected(false),
								);
							}
						}
					}
				}
			}
		}
	}
	(spawned_vehicle, spawned_kcc)
}

/// Advances kinematic bodies for scenes that drive scripted motion each fixed step.
pub fn step_scene_kinematics(world: &mut PhysicsWorld, kind: SceneKind, sim_time: f32, fixed_dt: f32) {
	if fixed_dt <= 0.0 {
		return;
	}
	match kind {
		SceneKind::KinematicPlatformCarry => {
			let kin: Option<BodyHandle> = world
				.iter_bodies()
				.find(|b| b.body_type() == BodyType::Kinematic)
				.map(|b| b.handle);
			if let Some(h) = kin {
				let x = (sim_time * 1.2).sin() * 4.0;
				let target = Pose::from_position(Vec3::new(x, 1.0, 0.0));
				if let Ok(mut body) = world.body_mut(h) {
					let _ = body.move_kinematic_to(&target, fixed_dt);
				}
			}
		}
		SceneKind::KinematicSweeperFan => {
			let kin: Option<BodyHandle> = world
				.iter_bodies()
				.find(|b| b.body_type() == BodyType::Kinematic)
				.map(|b| b.handle);
			if let Some(h) = kin {
				let target = Pose::new(Vec3::new(0.0, 0.55, 0.0), Quat::from_rotation_y(sim_time * 15.0));
				if let Ok(mut body) = world.body_mut(h) {
					let _ = body.move_kinematic_to(&target, fixed_dt);
				}
			}
		}
		SceneKind::KinematicCrusher => {
			let kins: Vec<(BodyHandle, f32)> = world
				.iter_bodies()
				.filter(|b| b.body_type() == BodyType::Kinematic)
				.map(|b| (b.handle, b.pose.position.x))
				.collect();
			let d = (sim_time * 1.8).cos().mul_add(1.5, 3.5);
			for (h, cur_x) in kins {
				let target_x = if cur_x < 0.0 { -d } else { d };
				let target = Pose::from_position(Vec3::new(target_x, 1.8, 0.0));
				if let Ok(mut body) = world.body_mut(h) {
					let _ = body.move_kinematic_to(&target, fixed_dt);
				}
			}
		}
		_ => {}
	}
}
