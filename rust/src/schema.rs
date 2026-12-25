//! The small data model the cutter passes between its stages.

use crate::num::{min_by_key, round_even};

/// A rectangle in page pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }

    pub fn x2(&self) -> f64 {
        self.x + self.w
    }

    pub fn y2(&self) -> f64 {
        self.y + self.h
    }

    pub fn centre(&self) -> (f64, f64) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }

    pub fn area(&self) -> f64 {
        self.w.max(0.0) * self.h.max(0.0)
    }

    pub fn intersection(&self, other: &Rect) -> f64 {
        (self.x2().min(other.x2()) - self.x.max(other.x)).max(0.0)
            * (self.y2().min(other.y2()) - self.y.max(other.y)).max(0.0)
    }

    pub fn iou(&self, other: &Rect) -> f64 {
        let shared = self.intersection(other);
        let union = self.area() + other.area() - shared;
        if union > 0.0 { shared / union } else { 0.0 }
    }

    pub fn contains(&self, (x, y): (f64, f64)) -> bool {
        self.x <= x && x <= self.x2() && self.y <= y && y <= self.y2()
    }

    pub fn clipped(&self, width: usize, height: usize) -> Option<Rect> {
        let (left, top) = (self.x.max(0.0), self.y.max(0.0));
        let (right, bottom) = (self.x2().min(width as f64), self.y2().min(height as f64));
        (right > left && bottom > top).then(|| Rect::new(left, top, right - left, bottom - top))
    }

    /// `[x, y, w, h]` as integers, at least one pixel a side.
    pub fn rounded(&self) -> [i64; 4] {
        [round_even(self.x), round_even(self.y), round_even(self.w).max(1), round_even(self.h).max(1)]
    }
}

/// One detected character box and the detector's score for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub rect: Rect,
    pub score: f64,
}

/// A line as a transcription gives it: a box, a reading direction and its text.
#[derive(Clone, Debug)]
pub struct Line {
    pub id: String,
    pub text: String,
    pub vertical: bool,
    pub rect: Option<Rect>,
    pub seq: usize,
}

/// How a candidate box was made of a line's cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Box,
    Part,
    Merge,
    Ink,
    Mixed,
}

impl Kind {
    pub const ALL: [Kind; 5] = [Kind::Box, Kind::Part, Kind::Merge, Kind::Ink, Kind::Mixed];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Box => "box",
            Kind::Part => "part",
            Kind::Merge => "merge",
            Kind::Ink => "ink",
            Kind::Mixed => "mixed",
        }
    }
}

/// One character box of a page that has no transcription.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub rect: Rect,
    pub kind: Kind,
    pub probability: f64,
    pub detections: Vec<usize>,
}

/// Hierarchical layout of a scanned book page: outside -> page -> border -> inner areas.
#[derive(Clone, Debug, PartialEq)]
pub struct PageLayout {
    pub page_size: (usize, usize),
    pub page_box: Rect,
    pub inner_areas: Vec<Rect>,
    pub border_boxes: Vec<Rect>,
    pub gutter_box: Option<Rect>,
    pub is_spread: bool,
    pub has_border: bool,
    /// The page box is the whole frame because no outside-book background was trusted.
    pub page_abstained: bool,
}

impl PageLayout {
    /// Whether at least `min_overlap` of `rect` lies inside any inner text area.
    pub fn contains_box(&self, rect: &Rect, min_overlap: f64) -> bool {
        if self.inner_areas.is_empty() {
            return true;
        }
        let area = rect.area();
        area > 0.0 && self.inner_areas.iter().any(|inner| rect.intersection(inner) / area >= min_overlap)
    }

    /// The zone `rect` lies in: `inner`, `head`, `foot`, `margin`, `gutter`, `border` or `outside`.
    pub fn classify_box(&self, rect: &Rect, min_overlap: f64) -> &'static str {
        let area = rect.area();
        if area <= 0.0 || rect.intersection(&self.page_box) / area < min_overlap {
            return "outside";
        }
        if self.contains_box(rect, min_overlap) {
            return "inner";
        }
        let touches = |zone: &Rect| rect.intersection(zone) / area >= 0.25;
        if self.gutter_box.as_ref().is_some_and(touches) {
            return "gutter";
        }
        if self.border_boxes.iter().any(touches) {
            return "border";
        }
        let (x, y) = rect.centre();
        let nearest = min_by_key(&self.inner_areas, |inner| {
            let (cx, cy) = inner.centre();
            (x - cx).abs() + (y - cy).abs()
        });
        match nearest {
            Some(inner) if y < inner.y => "head",
            Some(inner) if y > inner.y2() => "foot",
            _ => "margin",
        }
    }
}
