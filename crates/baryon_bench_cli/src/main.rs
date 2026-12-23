// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Headless CLI tool for sequential physics engine benchmarking.
//!
//! Supports thread scaling (`--threads 1,4,max`), FNV-1a 64-bit state hash
//! determinism validation (`--check-determinism`), joint drift checks, and
//! multi-scene comparison of Baryon against an optional Observer ABI v1 plugin
//! with zero UI or rendering overhead.

use baryon_core::BodyType;
use baryon_dynamics::PhysicsWorld;
use baryon_scenes::{SceneKind, load_scene_full, step_scene_kinematics};
use observer_plugin_loader::LoadedPlugin;
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const FIXED_DT: f32 = 1.0 / 60.0;
const DEFAULT_SINGLE_FRAMES: u32 = 300;
const OBSERVER_BODY_DYNAMIC: u32 = 2;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone, Copy)]
struct SuiteEntry {
	scene_id: u32,
	default_frames: u32,
}

const SUITE_ALL: &[SuiteEntry] = &[
	// --- A. Professional Rigid-Body Stress & Accuracy ---
	SuiteEntry { scene_id: 0, default_frames: 900 },   // MassRatioStack100to1
	SuiteEntry { scene_id: 1, default_frames: 1200 },  // Pyramid15x15
	SuiteEntry { scene_id: 2, default_frames: 1200 },  // TallTower25
	SuiteEntry { scene_id: 3, default_frames: 600 },   // FrictionRampSweep
	SuiteEntry { scene_id: 4, default_frames: 900 },   // DynamicRain2000
	SuiteEntry { scene_id: 5, default_frames: 300 },   // ThinWallCcdMatrix
	// --- B. Joints & Constraints ---
	SuiteEntry { scene_id: 6, default_frames: 900 },   // HeavyChainPcg
	SuiteEntry { scene_id: 7, default_frames: 600 },   // JointBreakage
	SuiteEntry { scene_id: 8, default_frames: 900 },   // RevoluteAndPrismatic
	SuiteEntry { scene_id: 9, default_frames: 900 },   // SpringAndConeTwist
	SuiteEntry { scene_id: 10, default_frames: 900 },  // NewtonsCradle
	// --- C. Dynamic, Kinematic & Static Interactions ---
	SuiteEntry { scene_id: 11, default_frames: 900 },  // KinematicPlatformCarry
	SuiteEntry { scene_id: 12, default_frames: 900 },  // KinematicSweeperFan
	SuiteEntry { scene_id: 13, default_frames: 600 },  // KinematicCrusher
	SuiteEntry { scene_id: 14, default_frames: 900 },  // StaticMazeDynamicStress
	// --- D. Unique Visual Showcases ---
	SuiteEntry { scene_id: 15, default_frames: 1200 }, // WreckingBallPyramid
	SuiteEntry { scene_id: 16, default_frames: 1200 }, // SpiralDominoCascade
	// --- F. Industry-Standard Benchmark Scenes ---
	SuiteEntry { scene_id: 32, default_frames: 600 },  // ConvexVsMesh
	SuiteEntry { scene_id: 33, default_frames: 600 },  // RagdollPile
];

const SUITE_CORE: &[SuiteEntry] = &[
	SuiteEntry { scene_id: 1, default_frames: 900 },   // Pyramid15x15
	SuiteEntry { scene_id: 4, default_frames: 600 },   // DynamicRain2000
	SuiteEntry { scene_id: 5, default_frames: 300 },   // ThinWallCcdMatrix
	SuiteEntry { scene_id: 32, default_frames: 600 },  // ConvexVsMesh
	SuiteEntry { scene_id: 33, default_frames: 600 },  // RagdollPile
];

fn default_frames_for_scene(scene_id: u32) -> u32 {
	SUITE_ALL
		.iter()
		.find(|e| e.scene_id == scene_id)
		.map_or(DEFAULT_SINGLE_FRAMES, |e| e.default_frames)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuiteMode {
	All,
	Core,
}

impl SuiteMode {
	const fn as_str(self) -> &'static str {
		match self {
			Self::All => "all",
			Self::Core => "core",
		}
	}

	const fn entries(self) -> &'static [SuiteEntry] {
		match self {
			Self::All => SUITE_ALL,
			Self::Core => SUITE_CORE,
		}
	}
}

struct CliArgs {
	scene_id: u32,
	scenes: Option<Vec<u32>>,
	suite: Option<SuiteMode>,
	frames: Option<u32>,
	threads: Vec<usize>,
	check_determinism: bool,
	plugin: Option<PathBuf>,
	out: Option<PathBuf>,
	list_scenes: bool,
	show_help: bool,
}

#[derive(Debug, Clone, Serialize)]
struct EngineMetrics {
	threads: usize,
	avg_ms: f64,
	p50_ms: f64,
	p95_ms: f64,
	p99_ms: f64,
	max_ms: f64,
	total_ms: f64,
	steps_per_sec: f64,
	scaling_efficiency: f64,
	speedup: f64,
	state_hash: String,
	#[serde(skip_serializing_if = "Option::is_none")]
	deterministic_same_threads: Option<bool>,
	total_bodies: usize,
	dynamic_bodies: usize,
	first_sleep_frame: Option<u32>,
	full_sleep_frame: Option<u32>,
	final_sleeping_ratio: f64,
	final_top_y: f64,
	max_speed: f64,
	#[serde(skip_serializing_if = "Option::is_none")]
	max_joint_drift: Option<f64>,
	nan_or_inf_count: u64,
}

#[derive(Debug, Clone, Serialize)]
struct ThreadComparison {
	threads: usize,
	baryon: EngineMetrics,
	#[serde(skip_serializing_if = "Option::is_none")]
	plugin: Option<EngineMetrics>,
	#[serde(skip_serializing_if = "Option::is_none")]
	winner: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct DeterminismSummary {
	baryon_same_threads_all_ok: bool,
	baryon_cross_threads_ok: bool,
	#[serde(skip_serializing_if = "Option::is_none")]
	plugin_same_threads_all_ok: Option<bool>,
	#[serde(skip_serializing_if = "Option::is_none")]
	plugin_cross_threads_ok: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
struct SceneReport {
	scene_id: u32,
	scene_key: String,
	scene_name: String,
	frames: u32,
	dt: f32,
	threads: Vec<ThreadComparison>,
	#[serde(skip_serializing_if = "Option::is_none")]
	determinism: Option<DeterminismSummary>,
	baryon: EngineMetrics,
	#[serde(skip_serializing_if = "Option::is_none")]
	plugin: Option<EngineMetrics>,
	#[serde(skip_serializing_if = "Option::is_none")]
	winner: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct SummaryReport {
	total_scenes: usize,
	baryon_wins: usize,
	plugin_wins: usize,
	avg_speedup: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
	suite: String,
	plugin_name: Option<String>,
	fixed_dt: f32,
	threads_requested: Vec<usize>,
	check_determinism: bool,
	summary: SummaryReport,
	scenes: Vec<SceneReport>,
}

#[derive(Debug, Clone, Copy)]
struct TimingStats {
	avg_ms: f64,
	p50_ms: f64,
	p95_ms: f64,
	p99_ms: f64,
	max_ms: f64,
	total_ms: f64,
	steps_per_sec: f64,
}

fn fnv1a_update_bytes(hash: &mut u64, bytes: &[u8]) {
	for &b in bytes {
		*hash ^= u64::from(b);
		*hash = hash.wrapping_mul(FNV1A_PRIME);
	}
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
	if v == 0.0 {
		0.0_f32.to_bits()
	} else {
		v.to_bits()
	}
}

fn hash_body_states(states: &[(u64, [f32; 3], [f32; 4])]) -> u64 {
	let mut h = FNV1A_OFFSET_BASIS;
	for &(id, pos, rot) in states {
		fnv1a_update_bytes(&mut h, &id.to_le_bytes());
		for c in pos {
			fnv1a_update_bytes(&mut h, &canonical_f32_bits(c).to_le_bytes());
		}
		for c in rot {
			fnv1a_update_bytes(&mut h, &canonical_f32_bits(c).to_le_bytes());
		}
	}
	h
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
	if sorted.is_empty() {
		return 0.0;
	}
	let idx = ((sorted.len().saturating_sub(1)) as f64 * p).round() as usize;
	sorted[idx.min(sorted.len() - 1)]
}

fn summarize(samples: &mut [f64]) -> TimingStats {
	if samples.is_empty() {
		return TimingStats {
			avg_ms: 0.0,
			p50_ms: 0.0,
			p95_ms: 0.0,
			p99_ms: 0.0,
			max_ms: 0.0,
			total_ms: 0.0,
			steps_per_sec: 0.0,
		};
	}
	let total_ms: f64 = samples.iter().sum();
	let avg_ms = total_ms / samples.len() as f64;
	let steps_per_sec = if total_ms > 1e-9 {
		samples.len() as f64 / (total_ms / 1000.0)
	} else {
		0.0
	};
	samples.sort_by(f64::total_cmp);
	TimingStats {
		avg_ms,
		p50_ms: percentile_sorted(samples, 0.50),
		p95_ms: percentile_sorted(samples, 0.95),
		p99_ms: percentile_sorted(samples, 0.99),
		max_ms: samples[samples.len() - 1],
		total_ms,
		steps_per_sec,
	}
}

struct StabilityTracker {
	total_bodies: usize,
	dynamic_bodies: usize,
	first_sleep_frame: Option<u32>,
	full_sleep_frame: Option<u32>,
	final_sleeping_dynamic: usize,
	final_top_y: f64,
	max_speed: f64,
	max_joint_drift: Option<f64>,
	nan_or_inf_count: u64,
}

impl StabilityTracker {
	fn new(total_bodies: usize, dynamic_bodies: usize) -> Self {
		Self {
			total_bodies,
			dynamic_bodies,
			first_sleep_frame: None,
			full_sleep_frame: None,
			final_sleeping_dynamic: 0,
			final_top_y: 0.0,
			max_speed: 0.0,
			max_joint_drift: None,
			nan_or_inf_count: 0,
		}
	}

	fn begin_frame(&mut self) -> FrameAccum {
		FrameAccum {
			dynamic_count: 0,
			sleeping_count: 0,
			top_y: f64::NEG_INFINITY,
		}
	}

	fn observe_joint_drift(&mut self, drift: f64) {
		if drift.is_finite() {
			self.max_joint_drift = Some(self.max_joint_drift.map_or(drift, |prev| prev.max(drift)));
		} else {
			self.nan_or_inf_count += 1;
		}
	}

	fn finish_frame(&mut self, frame: u32, accum: FrameAccum, is_final: bool) {
		if accum.sleeping_count >= 1 && self.first_sleep_frame.is_none() {
			self.first_sleep_frame = Some(frame);
		}
		if accum.dynamic_count > 0
			&& accum.sleeping_count == accum.dynamic_count
			&& self.full_sleep_frame.is_none()
		{
			self.full_sleep_frame = Some(frame);
		}
		if is_final {
			self.dynamic_bodies = accum.dynamic_count;
			self.final_sleeping_dynamic = accum.sleeping_count;
			self.final_top_y = if accum.top_y.is_finite() {
				accum.top_y
			} else {
				0.0
			};
		}
	}

	fn observe_dynamic(
		&mut self,
		accum: &mut FrameAccum,
		pos: [f32; 3],
		lin_vel: [f32; 3],
		sleeping: bool,
	) {
		accum.dynamic_count += 1;
		if sleeping {
			accum.sleeping_count += 1;
		}
		let pos_finite = pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite();
		let vel_finite =
			lin_vel[0].is_finite() && lin_vel[1].is_finite() && lin_vel[2].is_finite();
		if !pos_finite || !vel_finite {
			self.nan_or_inf_count += 1;
			return;
		}
		let y = f64::from(pos[1]);
		if y > accum.top_y {
			accum.top_y = y;
		}
		let speed = (f64::from(lin_vel[0]).powi(2)
			+ f64::from(lin_vel[1]).powi(2)
			+ f64::from(lin_vel[2]).powi(2))
		.sqrt();
		if speed > self.max_speed {
			self.max_speed = speed;
		}
	}

	fn into_metrics(self, threads: usize, timing: TimingStats, state_hash: u64) -> EngineMetrics {
		let final_sleeping_ratio = if self.dynamic_bodies > 0 {
			self.final_sleeping_dynamic as f64 / self.dynamic_bodies as f64
		} else {
			0.0
		};
		EngineMetrics {
			threads,
			avg_ms: timing.avg_ms,
			p50_ms: timing.p50_ms,
			p95_ms: timing.p95_ms,
			p99_ms: timing.p99_ms,
			max_ms: timing.max_ms,
			total_ms: timing.total_ms,
			steps_per_sec: timing.steps_per_sec,
			scaling_efficiency: 1.0,
			speedup: 1.0,
			state_hash: format!("0x{state_hash:016x}"),
			deterministic_same_threads: None,
			total_bodies: self.total_bodies,
			dynamic_bodies: self.dynamic_bodies,
			first_sleep_frame: self.first_sleep_frame,
			full_sleep_frame: self.full_sleep_frame,
			final_sleeping_ratio,
			final_top_y: self.final_top_y,
			max_speed: self.max_speed,
			max_joint_drift: self.max_joint_drift,
			nan_or_inf_count: self.nan_or_inf_count,
		}
	}
}

struct FrameAccum {
	dynamic_count: usize,
	sleeping_count: usize,
	top_y: f64,
}

fn max_available_threads() -> usize {
	std::thread::available_parallelism()
		.map(std::num::NonZeroUsize::get)
		.unwrap_or(1)
}

fn parse_threads_list(raw: &str) -> Result<Vec<usize>, String> {
	let max_t = max_available_threads();
	let mut out = Vec::new();
	for part in raw.split(',') {
		let token = part.trim().to_ascii_lowercase();
		if token.is_empty() {
			continue;
		}
		let n = if token == "max" {
			max_t
		} else {
			token
				.parse::<usize>()
				.map_err(|_| format!("Invalid --threads entry '{part}' (expected integer or 'max')"))?
		};
		if n == 0 {
			return Err("--threads entries must be >= 1".to_owned());
		}
		if !out.contains(&n) {
			out.push(n);
		}
	}
	if out.is_empty() {
		return Err("--threads list cannot be empty".to_owned());
	}
	Ok(out)
}

fn default_threads_list() -> Vec<usize> {
	let max_t = max_available_threads();
	if max_t > 1 { vec![1, max_t] } else { vec![1] }
}

fn parse_scene_id(raw: &str) -> Result<u32, String> {
	if let Ok(id) = raw.parse::<u32>() {
		if (id as usize) < SceneKind::ALL.len() {
			return Ok(id);
		}
		return Err(format!(
			"Scene id {id} out of range (valid: 0..{})",
			SceneKind::ALL.len() - 1
		));
	}

	let needle = raw.trim().to_ascii_lowercase().replace(['-', '_', ' '], "");
	for (idx, kind) in SceneKind::ALL.iter().enumerate() {
		let debug_name = format!("{kind:?}").to_ascii_lowercase();
		let display_name = kind
			.name()
			.to_ascii_lowercase()
			.replace(['-', '_', ' ', '(', ')', '—', '&', ','], "");
		if debug_name == needle || display_name == needle {
			return Ok(idx as u32);
		}
	}

	Err(format!(
		"Unknown scene '{raw}'. Use --list-scenes to view valid IDs and names."
	))
}

fn parse_scenes_list(raw: &str) -> Result<Vec<u32>, String> {
	let mut ids = Vec::new();
	for part in raw.split(',') {
		let trimmed = part.trim();
		if trimmed.is_empty() {
			continue;
		}
		ids.push(parse_scene_id(trimmed)?);
	}
	if ids.is_empty() {
		return Err("--scenes list cannot be empty".to_owned());
	}
	Ok(ids)
}

fn parse_suite_mode(raw: &str) -> Result<SuiteMode, String> {
	match raw.trim().to_ascii_lowercase().as_str() {
		"all" => Ok(SuiteMode::All),
		"core" => Ok(SuiteMode::Core),
		other => Err(format!(
			"Unknown --suite value '{other}' (expected 'all' or 'core')."
		)),
	}
}

fn parse_args() -> Result<CliArgs, String> {
	let mut scene_id = 0_u32;
	let mut scenes = None;
	let mut suite = None;
	let mut frames = None;
	let mut threads = default_threads_list();
	let mut check_determinism = false;
	let mut plugin = None;
	let mut out = None;
	let mut list_scenes = false;
	let mut show_help = false;

	let mut iter = std::env::args().skip(1);
	while let Some(arg) = iter.next() {
		match arg.as_str() {
			"--scene" | "-s" => {
				let val = iter
					.next()
					.ok_or_else(|| "Missing value for --scene".to_owned())?;
				scene_id = parse_scene_id(&val)?;
			}
			"--scenes" => {
				let val = iter
					.next()
					.ok_or_else(|| "Missing value for --scenes".to_owned())?;
				scenes = Some(parse_scenes_list(&val)?);
			}
			"--suite" => {
				let val = iter
					.next()
					.ok_or_else(|| "Missing value for --suite".to_owned())?;
				suite = Some(parse_suite_mode(&val)?);
			}
			"--frames" | "-n" => {
				let val = iter
					.next()
					.ok_or_else(|| "Missing value for --frames".to_owned())?;
				let n = val
					.parse::<u32>()
					.map_err(|_| format!("Invalid --frames value: '{val}'"))?;
				if n == 0 {
					return Err("--frames must be >= 1".to_owned());
				}
				frames = Some(n);
			}
			"--threads" | "-t" => {
				let val = iter
					.next()
					.ok_or_else(|| "Missing value for --threads".to_owned())?;
				threads = parse_threads_list(&val)?;
			}
			"--check-determinism" => check_determinism = true,
			"--plugin" | "-p" => {
				let val = iter
					.next()
					.ok_or_else(|| "Missing value for --plugin".to_owned())?;
				plugin = Some(PathBuf::from(val));
			}
			"--out" | "-o" => {
				let val = iter
					.next()
					.ok_or_else(|| "Missing value for --out".to_owned())?;
				out = Some(PathBuf::from(val));
			}
			"--list-scenes" => list_scenes = true,
			"--help" | "-h" => show_help = true,
			other => {
				return Err(format!(
					"Unknown argument: '{other}'. Use --help for usage."
				));
			}
		}
	}

	Ok(CliArgs {
		scene_id,
		scenes,
		suite,
		frames,
		threads,
		check_determinism,
		plugin,
		out,
		list_scenes,
		show_help,
	})
}

fn print_help() {
	println!(
		"\
baryon-bench — Headless sequential physics benchmark (fixed dt = 1/60s)

USAGE:
    baryon-bench [OPTIONS]

OPTIONS:
    -s, --scene <id|name>     Scene index (0..{}) or name (default: 0)
        --scenes <a,b,c>      Comma-separated list of scene IDs or names
        --suite <all|core>    Run multi-scene PEEL-style suite (overrides --scene)
    -n, --frames <N>          Override fixed simulation steps globally
    -t, --threads <list>      Comma-separated thread counts, e.g. 1,4,max (default: 1,max)
        --check-determinism   Run each scene twice per thread count and compare FNV-1a hashes
    -p, --plugin <path>       Optional path to an Observer ABI v1 plugin (.dll/.so/.dylib)
    -o, --out <path.json>     Write structured JSON report to path
        --list-scenes         Print all available scene IDs and names
    -h, --help                Print this help message",
		SceneKind::ALL.len() - 1
	);
}

fn print_scenes() {
	println!("Available scenes ({}):", SceneKind::ALL.len());
	for (idx, kind) in SceneKind::ALL.iter().enumerate() {
		println!("  {idx:2}  {kind:?} — {}", kind.name());
	}
}

fn compute_baryon_max_joint_drift(world: &PhysicsWorld) -> Option<f64> {
	if world.joint_count() == 0 {
		return None;
	}
	let mut max_drift = 0.0_f64;
	for (_, joint) in world.iter_joints() {
		if !joint.common.is_enabled || joint.common.is_broken {
			continue;
		}
		let (Ok(ba), Ok(bb)) = (world.body(joint.common.body_a), world.body(joint.common.body_b))
		else {
			continue;
		};
		let wa = ba.pose.position + ba.pose.orientation * joint.common.local_anchor_a;
		let wb = bb.pose.position + bb.pose.orientation * joint.common.local_anchor_b;
		let d = (wa - wb).length();
		if d.is_finite() {
			max_drift = max_drift.max(f64::from(d));
		} else {
			return Some(f64::NAN);
		}
	}
	Some(max_drift)
}

fn compute_baryon_state_hash(world: &PhysicsWorld) -> u64 {
	let mut entries: Vec<_> = world
		.iter_bodies()
		.map(|b| {
			let p = b.pose.position;
			let q = b.pose.orientation;
			(b.handle, [p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
		})
		.collect();
	entries.sort_by_key(|e| e.0);
	let flat: Vec<(u64, [f32; 3], [f32; 4])> = entries
		.into_iter()
		.enumerate()
		.map(|(idx, (_, p, q))| (idx as u64, p, q))
		.collect();
	hash_body_states(&flat)
}

fn bench_baryon(scene: SceneKind, frames: u32, threads: usize) -> EngineMetrics {
	let mut world = PhysicsWorld::new();
	let mut settings = *world.settings();
	settings.thread_count = threads.max(1);
	world.set_settings(settings);

	let _ = load_scene_full(&mut world, scene);
	let total_bodies = world.body_count();
	let initial_dynamic = world
		.iter_bodies()
		.filter(|b| b.body_type() == BodyType::Dynamic)
		.count();
	let has_joints = world.joint_count() > 0;
	let mut tracker = StabilityTracker::new(total_bodies, initial_dynamic);

	let mut samples = Vec::with_capacity(frames as usize);
	for step_idx in 1..=frames {
		let sim_time = step_idx as f32 * FIXED_DT;
		step_scene_kinematics(&mut world, scene, sim_time, FIXED_DT);
		let start = Instant::now();
		world.step(FIXED_DT);
		let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
		samples.push(elapsed_ms);

		let mut accum = tracker.begin_frame();
		for body in world.iter_bodies() {
			if body.body_type() == BodyType::Dynamic {
				let p = body.pose.position;
				let v = body.motion.linear_velocity;
				tracker.observe_dynamic(&mut accum, [p.x, p.y, p.z], [v.x, v.y, v.z], body.is_sleeping());
			}
		}
		if has_joints && (step_idx % 10 == 0 || step_idx == frames)
			&& let Some(drift) = compute_baryon_max_joint_drift(&world)
		{
			tracker.observe_joint_drift(drift);
		}
		tracker.finish_frame(step_idx, accum, step_idx == frames);
	}
	let state_hash = compute_baryon_state_hash(&world);
	let timing = summarize(&mut samples);
	tracker.into_metrics(threads, timing, state_hash)
}

fn bench_plugin(
	plugin: &mut LoadedPlugin,
	scene_id: u32,
	frames: u32,
	threads: usize,
) -> Result<EngineMetrics, String> {
	let _ = plugin.set_threads(threads.max(1) as u32);
	plugin
		.load_scene(scene_id)
		.map_err(|rc| format!("plugin_load_scene({scene_id}) failed with code {rc}"))?;
	let initial_bodies = plugin.get_bodies();
	let total_bodies = initial_bodies.len();
	let initial_dynamic = initial_bodies
		.iter()
		.filter(|b| b.body_type == OBSERVER_BODY_DYNAMIC)
		.count();
	let mut tracker = StabilityTracker::new(total_bodies, initial_dynamic);

	let mut samples = Vec::with_capacity(frames as usize);
	let mut last_bodies = initial_bodies;
	for step_idx in 1..=frames {
		let start = Instant::now();
		let profile = plugin.step(FIXED_DT);
		let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
		let step_ms = if profile.total_ms > 0.0 {
			profile.total_ms
		} else {
			wall_ms
		};
		samples.push(step_ms);

		let bodies = plugin.get_bodies();
		let mut accum = tracker.begin_frame();
		for body in &bodies {
			if body.body_type == OBSERVER_BODY_DYNAMIC {
				tracker.observe_dynamic(&mut accum, body.pos, body.lin_vel, body.is_sleeping != 0);
			}
		}
		if (step_idx % 10 == 0 || step_idx == frames)
			&& let Some(drift) = plugin.max_joint_drift()
			&& (drift > 0.0 || scene_id == 33)
		{
			tracker.observe_joint_drift(f64::from(drift));
		}
		tracker.finish_frame(step_idx, accum, step_idx == frames);
		last_bodies = bodies;
	}

	let hash_entries: Vec<(u64, [f32; 3], [f32; 4])> = last_bodies
		.iter()
		.enumerate()
		.map(|(i, b)| (i as u64, b.pos, b.rot))
		.collect();
	let state_hash = hash_body_states(&hash_entries);
	let timing = summarize(&mut samples);
	Ok(tracker.into_metrics(threads, timing, state_hash))
}

fn format_sleep_frame(frame: Option<u32>) -> String {
	match frame {
		Some(f) => format!("f{f}"),
		None => "-".to_owned(),
	}
}

fn format_drift(drift: Option<f64>) -> String {
	match drift {
		Some(d) => format!("{d:.4}m"),
		None => "-".to_owned(),
	}
}

fn write_report_json(path: &Path, report: &BenchReport) -> Result<(), String> {
	if let Some(parent) = path.parent()
		&& !parent.as_os_str().is_empty()
	{
		fs::create_dir_all(parent).map_err(|e| {
			format!(
				"Failed to create output directory '{}': {e}",
				parent.display()
			)
		})?;
	}
	let json = serde_json::to_string_pretty(report)
		.map_err(|e| format!("Failed to serialize JSON report: {e}"))?;
	fs::write(path, json)
		.map_err(|e| format!("Failed to write report to '{}': {e}", path.display()))?;
	Ok(())
}

fn run_single_scene(
	scene_id: u32,
	frames: u32,
	threads_list: &[usize],
	check_determinism: bool,
	mut plugin: Option<&mut LoadedPlugin>,
	plugin_name: Option<&str>,
) -> Result<SceneReport, String> {
	let scene = SceneKind::ALL[scene_id as usize];
	let mut thread_results = Vec::with_capacity(threads_list.len());

	let mut baryon_base_sps: Option<f64> = None;
	let mut plugin_base_sps: Option<f64> = None;

	let mut baryon_same_all_ok = true;
	let mut plugin_same_all_ok = true;
	let mut baryon_hashes: Vec<(usize, String)> = Vec::new();
	let mut plugin_hashes: Vec<(usize, String)> = Vec::new();

	for &t in threads_list {
		let mut baryon = bench_baryon(scene, frames, t);
		if check_determinism {
			let baryon_check = bench_baryon(scene, frames, t);
			let same = baryon.state_hash == baryon_check.state_hash;
			baryon.deterministic_same_threads = Some(same);
			baryon_same_all_ok &= same;
		}
		baryon_hashes.push((t, baryon.state_hash.clone()));

		if t == 1 || baryon_base_sps.is_none() {
			baryon_base_sps = Some(baryon.steps_per_sec);
		}
		if let Some(base) = baryon_base_sps
			&& base > 1e-9
		{
			baryon.scaling_efficiency = baryon.steps_per_sec / base;
		}

		let (plugin_metrics, winner) = if let Some(ref mut plug) = plugin {
			let mut p = bench_plugin(plug, scene_id, frames, t)?;
			if check_determinism {
				let p_check = bench_plugin(plug, scene_id, frames, t)?;
				let same = p.state_hash == p_check.state_hash;
				p.deterministic_same_threads = Some(same);
				plugin_same_all_ok &= same;
			}
			plugin_hashes.push((t, p.state_hash.clone()));

			if t == 1 || plugin_base_sps.is_none() {
				plugin_base_sps = Some(p.steps_per_sec);
			}
			if let Some(base) = plugin_base_sps
				&& base > 1e-9
			{
				p.scaling_efficiency = p.steps_per_sec / base;
			}

			let speedup = if baryon.avg_ms > 1e-9 && p.avg_ms > 1e-9 {
				p.avg_ms / baryon.avg_ms
			} else {
				1.0
			};
			baryon.speedup = speedup;
			p.speedup = if speedup > 1e-9 { 1.0 / speedup } else { 1.0 };

			let winner_name = if baryon.avg_ms <= p.avg_ms {
				"Baryon".to_owned()
			} else {
				plugin_name.unwrap_or("Plugin").to_owned()
			};
			(Some(p), Some(winner_name))
		} else {
			(None, None)
		};

		thread_results.push(ThreadComparison {
			threads: t,
			baryon,
			plugin: plugin_metrics,
			winner,
		});
	}

	let determinism = if check_determinism {
		let baryon_cross = if let Some((_, first_h)) = baryon_hashes.first() {
			baryon_hashes.iter().all(|(_, h)| h == first_h)
		} else {
			true
		};
		let (p_same, p_cross) = if !plugin_hashes.is_empty() {
			let first_h = &plugin_hashes[0].1;
			let cross = plugin_hashes.iter().all(|(_, h)| h == first_h);
			(Some(plugin_same_all_ok), Some(cross))
		} else {
			(None, None)
		};
		Some(DeterminismSummary {
			baryon_same_threads_all_ok: baryon_same_all_ok,
			baryon_cross_threads_ok: baryon_cross,
			plugin_same_threads_all_ok: p_same,
			plugin_cross_threads_ok: p_cross,
		})
	} else {
		None
	};

	// Use the highest thread count entry as top-level summary metrics.
	let primary = thread_results
		.last()
		.expect("at least one thread count must be benchmarked");

	Ok(SceneReport {
		scene_id,
		scene_key: format!("{scene:?}"),
		scene_name: scene.name().to_owned(),
		frames,
		dt: FIXED_DT,
		baryon: primary.baryon.clone(),
		plugin: primary.plugin.clone(),
		winner: primary.winner.clone(),
		threads: thread_results,
		determinism,
	})
}

fn compute_summary(scenes: &[SceneReport]) -> SummaryReport {
	let mut baryon_wins = 0_usize;
	let mut plugin_wins = 0_usize;
	let mut log_speedup_sum = 0.0_f64;
	let mut speedup_count = 0_usize;

	for s in scenes {
		if let Some(ref p) = s.plugin {
			if s.baryon.avg_ms <= p.avg_ms {
				baryon_wins += 1;
			} else {
				plugin_wins += 1;
			}
			if s.baryon.speedup.is_finite() && s.baryon.speedup > 0.0 {
				log_speedup_sum += s.baryon.speedup.ln();
				speedup_count += 1;
			}
		}
	}

	let avg_speedup = if speedup_count > 0 {
		(log_speedup_sum / speedup_count as f64).exp()
	} else {
		1.0
	};

	SummaryReport {
		total_scenes: scenes.len(),
		baryon_wins,
		plugin_wins,
		avg_speedup,
	}
}

fn print_scene_table(report: &SceneReport, plugin_name: Option<&str>) {
	let name = plugin_name.unwrap_or("Plugin");
	let name_width = name.len().max(6);

	println!(
		"Scene [{}]: {} ({}) | {} frames | dt = 1/60s",
		report.scene_id, report.scene_key, report.scene_name, report.frames
	);
	println!(
		"{:<name_width$}  {:>3}  {:>8}  {:>9}  {:>7}  {:>6}  {:>7}  {:>8}  {:>5}  {:>18}",
		"Engine", "thr", "avg ms", "step/s", "scale", "sleep", "drift", "nan/inf", "det", "state_hash"
	);
	println!(
		"{:-<name_width$}  {:-<3}  {:-<8}  {:-<9}  {:-<7}  {:-<6}  {:-<7}  {:-<8}  {:-<5}  {:-<18}",
		"", "", "", "", "", "", "", "", "", ""
	);

	for tc in &report.threads {
		let b = &tc.baryon;
		let b_det = match b.deterministic_same_threads {
			Some(true) => "OK",
			Some(false) => "FAIL",
			None => "-",
		};
		println!(
			"{:<name_width$}  {:>3}  {:>8.3}  {:>9.1}  {:>6.2}x  {:>6}  {:>7}  {:>8}  {:>5}  {}",
			"Baryon",
			tc.threads,
			b.avg_ms,
			b.steps_per_sec,
			b.scaling_efficiency,
			format_sleep_frame(b.first_sleep_frame),
			format_drift(b.max_joint_drift),
			b.nan_or_inf_count,
			b_det,
			b.state_hash
		);
		if let Some(ref p) = tc.plugin {
			let p_det = match p.deterministic_same_threads {
				Some(true) => "OK",
				Some(false) => "FAIL",
				None => "-",
			};
			println!(
				"{:<name_width$}  {:>3}  {:>8.3}  {:>9.1}  {:>6.2}x  {:>6}  {:>7}  {:>8}  {:>5}  {}",
				name,
				tc.threads,
				p.avg_ms,
				p.steps_per_sec,
				p.scaling_efficiency,
				format_sleep_frame(p.first_sleep_frame),
				format_drift(p.max_joint_drift),
				p.nan_or_inf_count,
				p_det,
				p.state_hash
			);
		}
	}

	if let Some(ref det) = report.determinism {
		print!(
			"Determinism -> Baryon: same_threads={}, cross_threads={}",
			det.baryon_same_threads_all_ok, det.baryon_cross_threads_ok
		);
		if let (Some(ps), Some(pc)) = (det.plugin_same_threads_all_ok, det.plugin_cross_threads_ok) {
			print!(" | {name}: same_threads={ps}, cross_threads={pc}");
		}
		println!();
	}
	println!();
}

fn run() -> Result<(), String> {
	let args = parse_args()?;
	if args.show_help {
		print_help();
		return Ok(());
	}
	if args.list_scenes {
		print_scenes();
		return Ok(());
	}

	let mut plugin = if let Some(ref plugin_path) = args.plugin {
		Some(LoadedPlugin::load(plugin_path)?)
	} else {
		None
	};
	let plugin_name = plugin.as_ref().map(|p| p.name().to_owned());

	let (suite_label, scene_entries): (String, Vec<SuiteEntry>) = if let Some(ref list) = args.scenes {
		let entries = list
			.iter()
			.map(|&id| SuiteEntry {
				scene_id: id,
				default_frames: default_frames_for_scene(id),
			})
			.collect();
		("custom".to_owned(), entries)
	} else if let Some(suite_mode) = args.suite {
		(suite_mode.as_str().to_owned(), suite_mode.entries().to_vec())
	} else {
		(
			"single".to_owned(),
			vec![SuiteEntry {
				scene_id: args.scene_id,
				default_frames: args.frames.unwrap_or(DEFAULT_SINGLE_FRAMES),
			}],
		)
	};

	println!(
		"baryon-bench | suite='{suite_label}' | Baryon{} | threads={:?} | check_determinism={} | dt=1/60s",
		plugin_name
			.as_deref()
			.map_or_else(String::new, |n| format!(" vs {n}")),
		args.threads,
		args.check_determinism
	);
	println!();

	let mut reports = Vec::with_capacity(scene_entries.len());
	for entry in &scene_entries {
		let frames = args.frames.unwrap_or(entry.default_frames);
		let report = run_single_scene(
			entry.scene_id,
			frames,
			&args.threads,
			args.check_determinism,
			plugin.as_mut(),
			plugin_name.as_deref(),
		)?;
		print_scene_table(&report, plugin_name.as_deref());
		reports.push(report);
	}

	let summary = compute_summary(&reports);
	if plugin_name.is_some() {
		let p_name = plugin_name.as_deref().unwrap_or("Plugin");
		println!(
			"Summary: {} scenes | Baryon wins: {} | {} wins: {} | Geometric avg speedup (Baryon vs {}): {:.2}x",
			summary.total_scenes,
			summary.baryon_wins,
			p_name,
			summary.plugin_wins,
			p_name,
			summary.avg_speedup
		);
	}

	if let Some(ref out_path) = args.out {
		let bench_report = BenchReport {
			suite: suite_label,
			plugin_name,
			fixed_dt: FIXED_DT,
			threads_requested: args.threads,
			check_determinism: args.check_determinism,
			summary,
			scenes: reports,
		};
		write_report_json(out_path, &bench_report)?;
		println!("Report written to {}", out_path.display());
	}

	Ok(())
}

fn main() -> ExitCode {
	match run() {
		Ok(()) => ExitCode::SUCCESS,
		Err(err) => {
			eprintln!("error: {err}");
			ExitCode::FAILURE
		}
	}
}
