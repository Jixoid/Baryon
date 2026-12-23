// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::render_worker::RenderSignal;
use crate::renderer::{DebugRenderOptions, OrbitCamera};
use nimbus::core::{
	BoxConstraints, ButtonState, Cursor, DrawCtx, EventCtx, EventResponse, InputEvent, LayoutCtx, MouseButton,
	PropertyCtx, PropertyError, PropertyValue, Widget,
};
use nimbus::math::{Color, Rect, Vec2};
use nimbus::render2d::{Canvas2D, Font, FontManager, RectShape, TextShape};
use nimbus::rhi::{CommandManager, Device, ExternalMemoryHandle, Format, ImportedTexture};
use nimbus::theme::MonetRole;
use std::cell::Cell;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy)]
pub struct ViewportShared {
	pub camera: OrbitCamera,
	pub width: u32,
	pub height: u32,
	pub opts: DebugRenderOptions,
	pub is_dark: bool,
	pub follow_vehicle: bool,
	/// 0 = Single, 1 = Ghost overlay, 2 = Split side-by-side.
	pub view_mode: i32,
}

impl Default for ViewportShared {
	fn default() -> Self {
		Self {
			camera: OrbitCamera::default(),
			width: 840,
			height: 640,
			opts: DebugRenderOptions::default(),
			is_dark: true,
			follow_vehicle: true,
			view_mode: 0,
		}
	}
}

#[derive(Default)]
pub struct MochiViewportTexture {
	imported: Option<Box<dyn ImportedTexture>>,
	pub texture_id: Option<u32>,
	pub width: u32,
	pub height: u32,
}

impl MochiViewportTexture {
	pub fn import_target(
		&mut self,
		device: &dyn Device,
		cmd_mgr: &dyn CommandManager,
		handle: ExternalMemoryHandle,
		allocation_size: u64,
		width: u32,
		height: u32,
	) -> Result<u32, String> {
		device.wait_idle();
		let existing_tex_id = self.imported.as_ref().map(|t| t.texture_id());
		self.imported = None;

		let imported = device
			.import_external_texture(
				handle,
				allocation_size,
				width,
				height,
				Format::V4Norm8U,
				existing_tex_id,
			)
			.map_err(|e| format!("Failed to import Mochi external texture: {e}"))?;

		imported
			.transition_to_shader_read(cmd_mgr)
			.map_err(|e| format!("Failed to transition Mochi texture to shader read: {e}"))?;

		let tex_id = imported.texture_id();
		self.imported = Some(imported);
		self.texture_id = Some(tex_id);
		self.width = width;
		self.height = height;
		Ok(tex_id)
	}
}

/// Custom Nimbus widget hosting the 3D Mochi-rendered GPU viewport with LMB/RMB/MMB/Scroll camera control.
pub struct ObserverViewportWidget {
	viewport_shared: Arc<Mutex<ViewportShared>>,
	render_signal: Arc<RenderSignal>,
	pub mochi_tex: MochiViewportTexture,
	pub texture_id: Option<u32>,
	pub secondary_tex: MochiViewportTexture,
	pub secondary_tex_id: Option<u32>,
	pub split_active: bool,
	pub secondary_label: String,
	corner_radius: f32,
	border_width: f32,
	shadow_blur: f32,
	drag_button: Option<MouseButton>,
	last_pointer: Vec2<f32>,
	last_bounds: Cell<Rect<f32>>,
}

impl ObserverViewportWidget {
	#[must_use]
	pub fn new(viewport_shared: Arc<Mutex<ViewportShared>>, render_signal: Arc<RenderSignal>) -> Self {
		Self {
			viewport_shared,
			render_signal,
			mochi_tex: MochiViewportTexture::default(),
			texture_id: None,
			secondary_tex: MochiViewportTexture::default(),
			secondary_tex_id: None,
			split_active: false,
			secondary_label: String::new(),
			corner_radius: 16.0,
			border_width: 1.5,
			shadow_blur: 8.0,
			drag_button: None,
			last_pointer: Vec2::ZERO,
			last_bounds: Cell::new(Rect::ZERO),
		}
	}
}

impl Widget for ObserverViewportWidget {
	fn layout(&mut self, _ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
		let w = if constraints.max_width.is_finite() {
			constraints.max_width
		} else {
			640.0
		};
		let h = if constraints.max_height.is_finite() {
			constraints.max_height
		} else {
			480.0
		};
		let size = constraints.constrain(Vec2::new(w.max(64.0), h.max(64.0)));
		let target_w = (size.x as u32).clamp(160, 2560);
		let target_h = (size.y as u32).clamp(120, 1440);
		let mut resized = false;
		if let Ok(mut vp) = self.viewport_shared.lock()
			&& (vp.width != target_w || vp.height != target_h)
		{
			vp.width = target_w;
			vp.height = target_h;
			resized = true;
		}
		if resized {
			self.render_signal.notify();
		}
		size
	}

	fn draw(&self, ctx: &DrawCtx, canvas: &mut Canvas2D) {
		self.last_bounds.set(ctx.bounds);
		let monet = &ctx.theme.monet;
		let border_col = monet[MonetRole::SurfaceOutline];

		if self.split_active
			&& let (Some(left_tex), Some(right_tex)) = (self.texture_id, self.secondary_tex_id)
		{
			let bx = ctx.bounds.x();
			let by = ctx.bounds.y();
			let bw = ctx.bounds.width();
			let bh = ctx.bounds.height();
			let half_w = bw * 0.5;
			let left_rect = Rect::new(bx, by, half_w, bh);
			let right_rect = Rect::new(bx + half_w, by, bw - half_w, bh);

			canvas.draw(RectShape::new(left_rect, Color::WHITE).texture(left_tex));
			canvas.draw(RectShape::new(right_rect, Color::WHITE).texture(right_tex));

			// Outer border
			if self.border_width > 0.0 {
				canvas.draw(
					RectShape::new(ctx.bounds, Color::TRANSPARENT)
						.radius(self.corner_radius)
						.border(border_col, self.border_width),
				);
			}

			// Crisp vertical divider line between left and right halves
			let divider_w = 2.0_f32;
			canvas.draw(RectShape::new(
				Rect::new(bx + half_w - divider_w * 0.5, by, divider_w, bh),
				monet[MonetRole::Primary],
			));

			// Small corner labels ("Baryon" left, dynamic plugin name right)
			let fface = FontManager::default_font();
			let font_size = 11.5_f32;
			let pill_bg = Color::new(0.06, 0.08, 0.12, 0.78);
			let pill_fg = Color::new(0.95, 0.96, 0.99, 1.0);
			let right_label = if self.secondary_label.is_empty() {
				"Plugin"
			} else {
				self.secondary_label.as_str()
			};
			for (label, origin_x) in [("Baryon", bx + 10.0), (right_label, bx + half_w + 10.0)] {
				let (tw, _) = canvas.measure_text(label, font_size);
				let pill = Rect::new(origin_x, by + 10.0, tw + 16.0, 22.0);
				canvas.draw(
					RectShape::new(pill, pill_bg)
						.radius(6.0)
						.border(border_col, 0.75),
				);
				canvas.draw(TextShape::new(
					label,
					Font::new(fface, font_size),
					font_size,
					Vec2::new(origin_x + 8.0, by + 14.0),
					pill_fg,
				));
			}
		} else if let Some(tex_id) = self.texture_id {
			let mut shape = RectShape::new(ctx.bounds, Color::WHITE)
				.radius(self.corner_radius)
				.texture(tex_id);
			if self.border_width > 0.0 {
				shape = shape.border(border_col, self.border_width);
			}
			if self.shadow_blur > 0.0 {
				shape = shape.shadow(monet[MonetRole::Shadow], Vec2::new(0.0, 4.0), self.shadow_blur);
			}
			canvas.draw(shape);
		} else {
			let shape = RectShape::new(ctx.bounds, monet[MonetRole::SurfaceContainerLowest])
				.radius(self.corner_radius)
				.border(border_col, self.border_width);
			canvas.draw(shape);
		}
	}

	fn cursor(&self) -> Cursor {
		if self.drag_button.is_some() {
			Cursor::Grabbing
		} else {
			Cursor::Grab
		}
	}

	fn handle_event(&mut self, ctx: &mut EventCtx, event: &InputEvent) -> EventResponse {
		match event {
			InputEvent::PointerButton {
				button,
				state,
				position,
			} => match state {
				ButtonState::Pressed => {
					if matches!(button, MouseButton::Left | MouseButton::Right | MouseButton::Middle) {
						self.drag_button = Some(*button);
						self.last_pointer = *position;
						ctx.request_redraw();
						return EventResponse::Handled;
					}
				}
				ButtonState::Released => {
					if self.drag_button == Some(*button) {
						self.drag_button = None;
						ctx.request_redraw();
						return EventResponse::Handled;
					}
				}
			},
			InputEvent::PointerMoved { position } => {
				if let Some(btn) = self.drag_button {
					let dx = position.x - self.last_pointer.x;
					let dy = position.y - self.last_pointer.y;
					self.last_pointer = *position;
					if let Ok(mut vp) = self.viewport_shared.lock() {
						match btn {
							MouseButton::Left => vp.camera.orbit(dx, dy),
							MouseButton::Right | MouseButton::Middle => vp.camera.pan(dx, dy),
							_ => {}
						}
					}
					self.render_signal.notify();
					ctx.request_redraw();
					return EventResponse::Handled;
				}
			}
			InputEvent::PointerScroll { delta } if delta.y.abs() > 0.0 => {
				if let Ok(mut vp) = self.viewport_shared.lock() {
					vp.camera.zoom(delta.y * 12.0);
				}
				self.render_signal.notify();
				ctx.request_redraw();
				return EventResponse::Handled;
			}
			_ => {}
		}
		EventResponse::Ignored
	}

	fn set_property(&mut self, key: &str, value: &PropertyValue, _ctx: &PropertyCtx) -> Result<(), PropertyError> {
		match key {
			"corner_radius" => self.corner_radius = value.expect_f32()?,
			"border_width" => self.border_width = value.expect_f32()?,
			"shadow_blur" => self.shadow_blur = value.expect_f32()?,
			_ => return Err(PropertyError::NotFound),
		}
		Ok(())
	}
}
