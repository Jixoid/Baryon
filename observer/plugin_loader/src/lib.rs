// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Minimal, zero-dependency dynamic library loader for Observer physics plugins.
//!
//! Matches `observer/plugin_abi.h` (`OBSERVER_PLUGIN_ABI_VERSION == 1`).
//! All `unsafe` FFI is isolated inside this crate so `observer` itself remains
//! `#![forbid(unsafe_code)]`.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

/// Must match `OBSERVER_PLUGIN_ABI_VERSION` in `observer/plugin_abi.h`.
pub const PLUGIN_ABI_VERSION: u32 = 1;

/// C-compatible body state matching `ObserverBodyState` in `observer/plugin_abi.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PluginBodyState {
	pub pos: [f32; 3],
	pub rot: [f32; 4],
	pub lin_vel: [f32; 3],
	pub half_ext: [f32; 3],
	pub shape_kind: u32,
	pub body_type: u32,
	pub is_sleeping: u32,
	pub _pad: u32,
}

/// C-compatible step timing profile matching `ObserverStepProfile` in `observer/plugin_abi.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PluginStepProfile {
	pub total_ms: f64,
	pub integrator_ms: f64,
	pub ccd_ms: f64,
	pub broadphase_ms: f64,
	pub narrowphase_ms: f64,
	pub island_ms: f64,
	pub solver_ms: f64,
	pub island_count: u32,
	pub manifold_count: u32,
	pub contact_count: u32,
	pub broadphase_pair_count: u32,
}

type FnAbiVersion = unsafe extern "C" fn() -> u32;
type FnPluginName = unsafe extern "C" fn() -> *const c_char;
type FnCreate = unsafe extern "C" fn() -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnLoadScene = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type FnStep = unsafe extern "C" fn(*mut c_void, f32, *mut PluginStepProfile);
type FnGetBodies = unsafe extern "C" fn(*const c_void, *mut PluginBodyState, u32) -> u32;
type FnSetThreads = unsafe extern "C" fn(*mut c_void, u32);
type FnGetMaxJointDrift = unsafe extern "C" fn(*const c_void) -> f32;

#[cfg(windows)]
mod os {
	use std::ffi::{CStr, c_char, c_void};

	#[link(name = "kernel32")]
	unsafe extern "system" {
		fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
		fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
		fn FreeLibrary(h_module: *mut c_void) -> i32;
	}

	pub struct LibHandle(*mut c_void);

	impl LibHandle {
		pub fn open(path: &CStr) -> Result<Self, String> {
			let handle = unsafe { LoadLibraryA(path.as_ptr()) };
			if handle.is_null() {
				Err(format!("LoadLibraryA failed for {}", path.to_string_lossy()))
			} else {
				Ok(Self(handle))
			}
		}

		pub fn symbol(&self, name: &CStr) -> Result<*mut c_void, String> {
			let ptr = unsafe { GetProcAddress(self.0, name.as_ptr()) };
			if ptr.is_null() {
				Err(format!("Missing exported symbol '{}'", name.to_string_lossy()))
			} else {
				Ok(ptr)
			}
		}
	}

	impl Drop for LibHandle {
		fn drop(&mut self) {
			if !self.0.is_null() {
				unsafe {
					let _ = FreeLibrary(self.0);
				}
			}
		}
	}
}

#[cfg(unix)]
mod os {
	use std::ffi::{CStr, c_char, c_int, c_void};

	const RTLD_NOW: c_int = 2;
	const RTLD_LOCAL: c_int = 0;

	unsafe extern "C" {
		fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
		fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
		fn dlclose(handle: *mut c_void) -> c_int;
	}

	pub struct LibHandle(*mut c_void);

	impl LibHandle {
		pub fn open(path: &CStr) -> Result<Self, String> {
			let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
			if handle.is_null() {
				Err(format!("dlopen failed for {}", path.to_string_lossy()))
			} else {
				Ok(Self(handle))
			}
		}

		pub fn symbol(&self, name: &CStr) -> Result<*mut c_void, String> {
			let ptr = unsafe { dlsym(self.0, name.as_ptr()) };
			if ptr.is_null() {
				Err(format!("Missing exported symbol '{}'", name.to_string_lossy()))
			} else {
				Ok(ptr)
			}
		}
	}

	impl Drop for LibHandle {
		fn drop(&mut self) {
			if !self.0.is_null() {
				unsafe {
					let _ = dlclose(self.0);
				}
			}
		}
	}
}

/// Safe handle to a dynamically loaded physics engine plugin instance.
pub struct LoadedPlugin {
	// Field order matters: `ctx` is destroyed BEFORE `_lib` is unloaded in Drop.
	ctx: *mut c_void,
	name: String,
	fn_destroy: FnDestroy,
	fn_load_scene: FnLoadScene,
	fn_step: FnStep,
	fn_get_bodies: FnGetBodies,
	fn_set_threads: Option<FnSetThreads>,
	fn_get_max_joint_drift: Option<FnGetMaxJointDrift>,
	_lib: os::LibHandle,
}

// SAFETY: `LoadedPlugin` owns an exclusive opaque plugin instance and exposes
// mutation only via `&mut self` (and immutable body queries via `&self`),
// matching single-thread ownership inside Observer's physics thread.
unsafe impl Send for LoadedPlugin {}

impl LoadedPlugin {
	/// Loads a shared library implementing `observer/plugin_abi.h`, verifies its
	/// ABI version, reads its self-reported name, and creates a live instance.
	pub fn load(path: &Path) -> Result<Self, String> {
		if !path.exists() {
			return Err(format!("Plugin file not found: {}", path.display()));
		}
		if !path.is_file() {
			return Err(format!("Plugin path is not a file: {}", path.display()));
		}
		let path_str = path
			.to_str()
			.ok_or_else(|| format!("Plugin path is not valid UTF-8: {}", path.display()))?;
		let c_path = CString::new(path_str)
			.map_err(|_| format!("Plugin path contains interior NUL byte: {}", path.display()))?;

		let lib = os::LibHandle::open(&c_path)?;

		// SAFETY: Transmuting non-null symbol addresses resolved from the plugin library
		// to the C ABI function signatures defined in `observer/plugin_abi.h`.
		let fn_abi_version: FnAbiVersion = unsafe { std::mem::transmute(lib.symbol(c"plugin_abi_version")?) };
		let fn_plugin_name: FnPluginName = unsafe { std::mem::transmute(lib.symbol(c"plugin_name")?) };
		let fn_create: FnCreate = unsafe { std::mem::transmute(lib.symbol(c"plugin_create")?) };
		let fn_destroy: FnDestroy = unsafe { std::mem::transmute(lib.symbol(c"plugin_destroy")?) };
		let fn_load_scene: FnLoadScene = unsafe { std::mem::transmute(lib.symbol(c"plugin_load_scene")?) };
		let fn_step: FnStep = unsafe { std::mem::transmute(lib.symbol(c"plugin_step")?) };
		let fn_get_bodies: FnGetBodies = unsafe { std::mem::transmute(lib.symbol(c"plugin_get_bodies")?) };
		let fn_set_threads: Option<FnSetThreads> = lib
			.symbol(c"plugin_set_threads")
			.ok()
			.map(|ptr| unsafe { std::mem::transmute(ptr) });
		let fn_get_max_joint_drift: Option<FnGetMaxJointDrift> = lib
			.symbol(c"plugin_get_max_joint_drift")
			.ok()
			.map(|ptr| unsafe { std::mem::transmute(ptr) });

		let abi_ver = unsafe { fn_abi_version() };
		if abi_ver != PLUGIN_ABI_VERSION {
			return Err(format!(
				"ABI version mismatch for {}: expected {PLUGIN_ABI_VERSION}, got {abi_ver}",
				path.display()
			));
		}

		let name_ptr = unsafe { fn_plugin_name() };
		let name = if name_ptr.is_null() {
			path.file_stem()
				.and_then(|s| s.to_str())
				.unwrap_or("Plugin")
				.to_owned()
		} else {
			unsafe { CStr::from_ptr(name_ptr) }
				.to_string_lossy()
				.into_owned()
		};

		let ctx = unsafe { fn_create() };
		if ctx.is_null() {
			return Err(format!("plugin_create() returned null for '{name}'"));
		}

		Ok(Self {
			ctx,
			name,
			fn_destroy,
			fn_load_scene,
			fn_step,
			fn_get_bodies,
			fn_set_threads,
			fn_get_max_joint_drift,
			_lib: lib,
		})
	}

	/// Returns the self-reported engine display name from `plugin_name()`.
	#[must_use]
	pub fn name(&self) -> &str {
		&self.name
	}

	/// Configures worker thread count if the plugin exports optional `plugin_set_threads`.
	/// Returns `true` if the plugin supports runtime thread-count configuration.
	pub fn set_threads(&mut self, num_threads: u32) -> bool {
		if let Some(f) = self.fn_set_threads {
			unsafe {
				f(self.ctx, num_threads.max(1));
			}
			true
		} else {
			false
		}
	}

	/// Returns the maximum world-space joint anchor drift (meters) if the plugin
	/// exports optional `plugin_get_max_joint_drift`.
	#[must_use]
	pub fn max_joint_drift(&self) -> Option<f32> {
		self.fn_get_max_joint_drift.map(|f| unsafe { f(self.ctx) })
	}

	/// Resets the plugin world and loads `scene_id`.
	pub fn load_scene(&mut self, scene_id: u32) -> Result<(), i32> {
		let rc = unsafe { (self.fn_load_scene)(self.ctx, scene_id) };
		if rc == 0 { Ok(()) } else { Err(rc) }
	}

	/// Advances the plugin simulation by `fixed_dt` seconds and returns timings.
	pub fn step(&mut self, fixed_dt: f32) -> PluginStepProfile {
		let mut profile = PluginStepProfile::default();
		unsafe {
			(self.fn_step)(self.ctx, fixed_dt, &mut profile);
		}
		profile
	}

	/// Extracts all body states from the plugin world.
	#[must_use]
	pub fn get_bodies(&self) -> Vec<PluginBodyState> {
		let mut cap = 256_usize;
		let mut buf = vec![PluginBodyState::default(); cap];
		let total = unsafe { (self.fn_get_bodies)(self.ctx, buf.as_mut_ptr(), cap as u32) } as usize;
		if total > cap {
			cap = total;
			buf.resize(cap, PluginBodyState::default());
			let copied = unsafe { (self.fn_get_bodies)(self.ctx, buf.as_mut_ptr(), cap as u32) } as usize;
			buf.truncate(copied.min(cap));
		} else {
			buf.truncate(total);
		}
		buf
	}
}

impl Drop for LoadedPlugin {
	fn drop(&mut self) {
		if !self.ctx.is_null() {
			unsafe {
				(self.fn_destroy)(self.ctx);
			}
			self.ctx = std::ptr::null_mut();
		}
	}
}
