// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use nimbus::core::{BoxConstraints, DrawCtx, LayoutCtx, PropertyCtx, PropertyError, PropertyValue, Widget};
use nimbus::math::{Color, Rect, Vec2};
use nimbus::render2d::{Canvas2D, Font, FontManager, RectShape, TextShape};
use nimbus::theme::MonetRole;

const BUDGET_MS: f32 = 16.6;
const MAX_SAMPLES: usize = 120;

/// Rolling bar chart displaying recent physics step times (ms) with a 16.6 ms reference line
/// and an optional secondary engine comparison trace.
pub struct StepTimeChart {
	samples: Vec<f32>,
	secondary_samples: Vec<f32>,
	height: f32,
}

impl Default for StepTimeChart {
	fn default() -> Self {
		Self {
			samples: Vec::with_capacity(MAX_SAMPLES),
			secondary_samples: Vec::with_capacity(MAX_SAMPLES),
			height: 84.0,
		}
	}
}

impl StepTimeChart {
	pub fn set_samples(&mut self, data: impl Iterator<Item = f64>) {
		self.samples.clear();
		for v in data.take(MAX_SAMPLES) {
			self.samples.push(v as f32);
		}
	}

	pub fn set_secondary_samples(&mut self, data: impl Iterator<Item = f64>) {
		self.secondary_samples.clear();
		for v in data.take(MAX_SAMPLES) {
			self.secondary_samples.push(v as f32);
		}
	}

	pub fn clear(&mut self) {
		self.samples.clear();
		self.secondary_samples.clear();
	}
}

impl Widget for StepTimeChart {
	fn layout(&mut self, _ctx: &mut LayoutCtx, constraints: BoxConstraints) -> Vec2<f32> {
		let w = if constraints.max_width.is_finite() {
			constraints.max_width
		} else {
			240.0
		};
		constraints.constrain(Vec2::new(w, self.height))
	}

	fn draw(&self, ctx: &DrawCtx, canvas: &mut Canvas2D) {
		let monet = &ctx.theme.monet;
		let bounds = ctx.bounds;
		if bounds.width() < 8.0 || bounds.height() < 8.0 {
			return;
		}

		let pad_x = 6.0_f32;
		let pad_top = 16.0_f32;
		let pad_bottom = 6.0_f32;
		let plot_x = bounds.x() + pad_x;
		let plot_y = bounds.y() + pad_top;
		let plot_w = (bounds.width() - pad_x * 2.0).max(1.0);
		let plot_h = (bounds.height() - pad_top - pad_bottom).max(1.0);

		// Background container
		canvas.draw(
			RectShape::new(bounds, monet[MonetRole::SurfaceContainerLow])
				.radius(8.0)
				.border(monet[MonetRole::SurfaceOutline], 0.75),
		);

		let primary_peak = self.samples.iter().copied().fold(0.0_f32, f32::max);
		let secondary_peak = self.secondary_samples.iter().copied().fold(0.0_f32, f32::max);
		let peak = primary_peak.max(secondary_peak);
		let scale_max = (peak * 1.15).max(BUDGET_MS * 1.15).max(20.0);

		// Primary bars
		if !self.samples.is_empty() {
			let slot_w = plot_w / MAX_SAMPLES as f32;
			let bar_w = (slot_w - 0.5).max(1.0);
			let start_slot = MAX_SAMPLES.saturating_sub(self.samples.len());
			for (i, &ms) in self.samples.iter().enumerate() {
				let norm = (ms / scale_max).clamp(0.0, 1.0);
				let bh = (norm * plot_h).max(1.5);
				let bx = (start_slot + i) as f32 * slot_w + plot_x;
				let by = plot_y + plot_h - bh;
				let color = if ms > BUDGET_MS {
					Color::new(0.95, 0.36, 0.38, 0.92)
				} else if ms > BUDGET_MS * 0.5 {
					Color::new(0.95, 0.72, 0.28, 0.90)
				} else {
					Color::new(0.32, 0.78, 0.62, 0.88)
				};
				canvas.draw(RectShape::new(Rect::new(bx, by, bar_w, bh), color));
			}
		}

		// Secondary engine comparison trace overlay
		if !self.secondary_samples.is_empty() {
			let slot_w = plot_w / MAX_SAMPLES as f32;
			let start_slot = MAX_SAMPLES.saturating_sub(self.secondary_samples.len());
			let overlay_col = Color::new(0.62, 0.54, 0.98, 0.95);
			for (i, &ms) in self.secondary_samples.iter().enumerate() {
				let norm = (ms / scale_max).clamp(0.0, 1.0);
				let by = plot_y + plot_h * (1.0 - norm);
				let bx = (start_slot + i) as f32 * slot_w + plot_x;
				canvas.draw(RectShape::new(Rect::new(bx, by - 1.5, slot_w.max(2.0), 2.5), overlay_col));
			}
		}

		// 16.6 ms reference line
		let budget_norm = (BUDGET_MS / scale_max).clamp(0.0, 1.0);
		let ref_y = plot_y + plot_h * (1.0 - budget_norm);
		let ref_color = Color::new(0.95, 0.42, 0.46, 0.65);
		let mut dash_x = plot_x;
		let end_x = plot_x + plot_w;
		while dash_x < end_x {
			let dw = (end_x - dash_x).min(5.0);
			canvas.draw(RectShape::new(Rect::new(dash_x, ref_y, dw, 1.0), ref_color));
			dash_x += 8.0;
		}

		// Labels
		let fface = FontManager::default_font();
		let font = Font::new(fface, 10.5);
		let peak_label = format!("peak {peak:.2} ms");
		canvas.draw(TextShape::new(
			&peak_label,
			font.clone(),
			10.5,
			Vec2::new(bounds.x() + pad_x, bounds.y() + 3.0),
			monet[MonetRole::OnSurfaceVariant],
		));
		let ref_label = "16.6 ms";
		let (rw, _) = canvas.measure_text(ref_label, 10.0);
		let ref_font = Font::new(fface, 10.0);
		canvas.draw(TextShape::new(
			ref_label,
			ref_font,
			10.0,
			Vec2::new((end_x - rw).max(plot_x), (ref_y - 12.0).max(bounds.y() + 2.0)),
			ref_color,
		));
	}

	fn set_property(&mut self, key: &str, value: &PropertyValue, _ctx: &PropertyCtx) -> Result<(), PropertyError> {
		match key {
			"height" => {
				self.height = value.expect_f32()?.max(24.0);
				Ok(())
			}
			_ => Err(PropertyError::NotFound),
		}
	}
}
