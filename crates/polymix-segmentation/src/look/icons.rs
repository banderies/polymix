//! Icons of the tools and the segment list, drawn as strokes so they stay sharp at any size
//! and take any colour. On a grid of 16 × 16.

use crate::effects::Effect;
use crate::segmentation::Status;
use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke};

struct Pen<'a> {
    p: &'a Painter,
    r: Rect,
    c: Color32,
}

impl Pen<'_> {
    fn k(&self) -> f32 {
        self.r.width() / 16.0
    }
    fn at(&self, (x, y): (f32, f32)) -> Pos2 {
        self.r.min + egui::vec2(x, y) * self.k()
    }
    fn stroke(&self) -> Stroke {
        Stroke::new(1.3 * self.k().max(1.0), self.c)
    }
    fn line(&self, pts: &[(f32, f32)]) {
        self.p.line(pts.iter().map(|&q| self.at(q)).collect(), self.stroke());
    }
    fn closed(&self, pts: &[(f32, f32)]) {
        self.p.add(Shape::closed_line(pts.iter().map(|&q| self.at(q)).collect(), self.stroke()));
    }
    fn fill(&self, pts: &[(f32, f32)], alpha: f32) {
        self.p.add(Shape::convex_polygon(pts.iter().map(|&q| self.at(q)).collect(), self.c.gamma_multiply(alpha), Stroke::NONE));
    }
    fn dashed(&self, pts: &[(f32, f32)]) {
        let pts: Vec<Pos2> = pts.iter().map(|&q| self.at(q)).collect();
        self.p.extend(Shape::dashed_line(&pts, self.stroke(), 2.0 * self.k(), 1.6 * self.k()));
    }
    fn circle(&self, c: (f32, f32), r: f32) {
        self.p.circle_stroke(self.at(c), r * self.k(), self.stroke());
    }
    fn dot(&self, c: (f32, f32), r: f32) {
        self.p.circle_filled(self.at(c), r * self.k(), self.c);
    }
    fn bar(&self, x: f32, top: f32, alpha: f32) {
        self.p.rect_filled(Rect::from_min_max(self.at((x, top)), self.at((x + 2.0, 14.0))), 0.0, self.c.gamma_multiply(alpha));
    }
    /// Points on an ellipse from angle `a` to `b` (turns, clockwise from the right).
    fn arc(c: (f32, f32), rx: f32, ry: f32, a: f32, b: f32) -> Vec<(f32, f32)> {
        (0..=20).map(|k| std::f32::consts::TAU * (a + (b - a) * k as f32 / 20.0)).map(|t| (c.0 + rx * t.cos(), c.1 + ry * t.sin())).collect()
    }
}

pub fn tool(painter: &Painter, rect: Rect, e: Effect, colour: Color32) {
    let p = Pen { p: painter, r: rect, c: colour };
    match e {
        // A histogram, its upper part taken.
        Effect::Threshold => {
            for (x, top, a) in [(1.0, 9.0, 0.45), (4.0, 5.0, 0.45), (8.5, 8.0, 1.0), (11.5, 4.0, 1.0)] {
                p.bar(x, top, a);
            }
            p.line(&[(7.3, 1.5), (7.3, 14.5)]);
        }
        // A seed, growing outwards.
        Effect::ThresholdGrow => {
            p.dot((8.0, 8.0), 2.4);
            for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                let q = |a: f32, s: f32| (8.0 + dx * a - dy * s, 8.0 + dy * a + dx * s);
                p.line(&[q(4.2, 0.0), q(7.0, 0.0)]);
                p.line(&[q(5.2, -1.8), q(7.0, 0.0), q(5.2, 1.8)]);
            }
        }
        // A drop.
        Effect::FloodFill => {
            let mut drop = vec![(8.0, 1.5)];
            drop.extend(Pen::arc((8.0, 9.8), 4.6, 4.6, -0.05, 0.55));
            p.closed(&drop);
            p.fill(&Pen::arc((8.0, 9.8), 4.4, 4.4, 0.0, 0.5), 0.8);
        }
        // An outline found by the pointer.
        Effect::LevelTracing => {
            p.closed(&[(3.0, 5.0), (6.5, 2.0), (11.0, 3.0), (13.5, 7.0), (11.0, 10.0), (11.5, 13.0), (6.5, 13.5), (3.5, 10.5)]);
            p.dot((7.8, 7.8), 1.6);
        }
        // Two seeds and what each has taken.
        Effect::GrowFromSeeds => {
            p.circle((5.2, 6.0), 3.9);
            p.circle((11.2, 10.6), 3.4);
            p.dot((5.2, 6.0), 1.4);
            p.dot((11.2, 10.6), 1.4);
        }
        // Two basins filled to the ridge.
        Effect::Watershed => {
            p.fill(&[(2.4, 8.0), (6.4, 8.0), (4.5, 13.0)], 0.8);
            p.fill(&[(9.6, 8.0), (13.6, 8.0), (11.5, 13.0)], 0.8);
            p.line(&[(1.0, 4.0), (4.5, 13.2), (8.0, 3.0), (11.5, 13.2), (15.0, 4.0)]);
        }
        // Fronts running from a start.
        Effect::FastMarching => {
            p.dot((3.0, 8.0), 1.8);
            for r in [4.2, 7.4, 10.6] {
                p.line(&Pen::arc((3.0, 8.0), r, r, -0.13, 0.13));
            }
        }
        // A rough outline drawn to a smooth one.
        Effect::LevelSet => {
            p.circle((8.0, 8.0), 3.6);
            p.dashed(&Pen::arc((8.0, 8.0), 6.6, 6.6, 0.0, 1.0));
        }
        // A path between two ends.
        Effect::GuidedVessel => {
            let s: Vec<(f32, f32)> = (0..=20).map(|k| k as f32 / 20.0).map(|t| (3.0 + 10.0 * t, 8.0 - 5.0 * (t * std::f32::consts::PI * 2.0 - 1.57).sin().clamp(-1.0, 1.0) * 0.9)).collect();
            p.line(&s);
            p.dot(s[0], 2.0);
            p.dot(s[20], 2.0);
        }
        Effect::Paint => {
            p.line(&[(14.0, 2.0), (8.0, 8.6)]);
            p.line(&[(12.6, 1.4), (6.8, 7.6), (8.8, 9.6), (14.6, 3.4)]);
            p.fill(&[(6.2, 8.4), (8.2, 10.4), (7.0, 13.2), (1.6, 14.4), (3.8, 11.6), (4.0, 9.4)], 1.0);
        }
        Effect::Erase => {
            p.closed(&[(9.6, 2.2), (14.2, 6.8), (8.0, 13.0), (5.4, 13.0), (2.2, 9.6)]);
            p.fill(&[(5.9, 5.9), (10.5, 10.5), (8.0, 13.0), (5.4, 13.0), (2.2, 9.6)], 0.8);
            p.line(&[(7.0, 14.2), (14.6, 14.2)]);
        }
        Effect::Draw => {
            p.closed(&[(11.4, 1.8), (14.2, 4.6), (5.4, 13.4), (1.8, 14.2), (2.6, 10.6)]);
            p.line(&[(9.2, 4.0), (12.0, 6.8)]);
        }
        Effect::Scissors => {
            p.circle((3.8, 12.2), 2.2);
            p.circle((12.2, 12.2), 2.2);
            p.line(&[(5.2, 10.4), (11.6, 1.6)]);
            p.line(&[(10.8, 10.4), (4.4, 1.6)]);
        }
        Effect::DrawTube => {
            p.line(&[(2.2, 9.6), (9.6, 2.2)]);
            p.line(&[(6.4, 13.8), (13.8, 6.4)]);
            p.line(&Pen::arc((4.3, 11.7), 2.9, 2.9, 0.125, 0.625));
            p.circle((11.7, 4.3), 2.9);
        }
        // A closed shape through points.
        Effect::SurfaceCut => {
            let q = [(8.0, 2.2), (13.8, 6.4), (11.6, 13.2), (4.4, 13.2), (2.2, 6.4)];
            p.closed(&q);
            for c in q {
                p.dot(c, 1.7);
            }
        }
        // Part of a whole.
        Effect::SelectPart => {
            p.circle((8.0, 8.0), 6.2);
            let mut half = Pen::arc((8.0, 8.0), 6.0, 6.0, -0.2, 0.2);
            half.push((8.0, 8.0));
            p.p.add(Shape::Path(egui::epaint::PathShape::convex_polygon(half.iter().map(|&q| p.at(q)).collect(), p.c, Stroke::NONE)));
        }
        Effect::Islands => {
            p.dot((5.4, 6.0), 3.8);
            p.dot((12.4, 5.0), 1.8);
            p.dot((11.0, 11.8), 2.6);
            p.dot((4.6, 13.2), 1.2);
        }
        Effect::Margin => {
            p.fill(&[(5.0, 5.0), (11.0, 5.0), (11.0, 11.0), (5.0, 11.0)], 0.9);
            p.dashed(&[(2.0, 2.0), (14.0, 2.0), (14.0, 14.0), (2.0, 14.0), (2.0, 2.0)]);
        }
        // Jagged above, smooth below.
        Effect::Smoothing => {
            p.line(&[(1.5, 6.4), (4.0, 2.4), (5.6, 5.8), (8.0, 2.0), (10.2, 6.2), (12.2, 2.8), (14.5, 6.0)]);
            let w: Vec<(f32, f32)> = (0..=24).map(|k| k as f32 / 24.0).map(|t| (1.5 + 13.0 * t, 11.6 - 1.9 * (t * std::f32::consts::TAU).sin())).collect();
            p.line(&w);
        }
        Effect::Hollow => {
            p.circle((8.0, 8.0), 6.4);
            p.circle((8.0, 8.0), 3.4);
            p.p.circle_stroke(p.at((8.0, 8.0)), 4.9 * p.k(), Stroke::new(2.6 * p.k(), p.c.gamma_multiply(0.45)));
        }
        Effect::Logical => {
            p.circle((5.8, 8.0), 4.4);
            p.circle((10.2, 8.0), 4.4);
            p.fill(&[(8.0, 4.3), (9.6, 6.0), (10.1, 8.0), (9.6, 10.0), (8.0, 11.7), (6.4, 10.0), (5.9, 8.0), (6.4, 6.0)], 1.0);
        }
        // Slices, the middle one filled in.
        Effect::FillBetweenSlices => {
            let slice = |y: f32| [(1.6, y), (5.0, y - 2.8), (14.4, y - 2.8), (11.0, y), (1.6, y)];
            p.line(&slice(4.8));
            p.dashed(&slice(9.4));
            p.line(&slice(14.0));
        }
        Effect::Engrave => {
            p.line(&[(4.0, 3.4), (12.0, 3.4)]);
            p.line(&[(8.0, 3.4), (8.0, 11.0)]);
            p.line(&[(1.6, 9.0), (1.6, 14.0), (14.4, 14.0), (14.4, 9.0)]);
        }
        Effect::MaskVolume => {
            p.closed(&[(2.0, 2.0), (14.0, 2.0), (14.0, 14.0), (2.0, 14.0)]);
            p.dot((8.0, 8.0), 3.6);
        }
        Effect::SplitVolume => {
            for (x, y) in [(1.8, 1.8), (9.2, 1.8), (1.8, 9.2), (9.2, 9.2)] {
                p.closed(&[(x, y), (x + 5.0, y), (x + 5.0, y + 5.0), (x, y + 5.0)]);
            }
        }
    }
}

/// Shown, or hidden (struck through).
pub fn eye(painter: &Painter, rect: Rect, open: bool, colour: Color32) {
    let p = Pen { p: painter, r: rect, c: colour };
    let lid = |s: f32| (0..=12).map(|k| k as f32 / 12.0).map(|t| (1.0 + 14.0 * t, 8.0 - s * 4.6 * (t * std::f32::consts::PI).sin())).collect::<Vec<_>>();
    p.line(&lid(1.0));
    p.line(&lid(-1.0));
    p.dot((8.0, 8.0), 2.1);
    if !open {
        p.line(&[(2.5, 14.0), (13.5, 2.0)]);
    }
}

/// A segment's status, told by its shape as well as its colour.
pub fn status(painter: &Painter, rect: Rect, s: Status, colour: Color32) {
    let p = Pen { p: painter, r: rect, c: colour };
    match s {
        Status::NotStarted => p.circle((8.0, 8.0), 5.4),
        Status::InProgress => {
            p.circle((8.0, 8.0), 5.4);
            p.fill(&Pen::arc((8.0, 8.0), 5.2, 5.2, -0.25, 0.25), 1.0);
        }
        Status::Completed => {
            p.circle((8.0, 8.0), 6.2);
            p.line(&[(5.0, 8.2), (7.2, 10.4), (11.2, 5.8)]);
        }
        Status::Flagged => {
            p.line(&[(4.0, 1.8), (4.0, 14.4)]);
            p.fill(&[(4.0, 2.2), (13.0, 5.2), (4.0, 8.4)], 1.0);
        }
    }
}
