use super::ShotSpan;

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Range {
    pub first: f64,
    pub last: f64,
}

impl Range {
    pub fn all(span: &ShotSpan) -> Self {
        Self::new(f64::from(span.start_frame), f64::from(span.end_frame - 1))
    }

    pub fn new(first: f64, last: f64) -> Self {
        Self { first, last }
    }

    pub fn extent(self) -> f64 {
        self.last - self.first
    }

    pub fn bounded(self, full: Self, minimum: f64) -> Self {
        if full.extent() <= minimum || self.extent() >= full.extent() {
            return full;
        }
        let length = self.extent().max(minimum);
        let first = self.first.clamp(full.first, full.last - length);
        Self::new(first, first + length)
    }

    pub fn contains(self, frame: u32) -> bool {
        (self.first..=self.last).contains(&f64::from(frame))
    }

    pub fn at(self, fraction: f64) -> f64 {
        self.first + self.extent() * fraction.clamp(0.0, 1.0)
    }

    pub fn fraction(self, frame: f64) -> f64 {
        (frame - self.first) / self.extent().max(1.0)
    }

    pub fn zoom(self, anchor: f64, scale: f64, full: Self, minimum: f64) -> Self {
        let fraction = self.fraction(anchor).clamp(0.0, 1.0);
        let length = (self.extent() * scale).clamp(minimum.min(full.extent()), full.extent());
        let first = anchor - fraction * length;
        Self::new(first, first + length).bounded(full, minimum)
    }

    pub fn scroll(self, delta: f64, full: Self, minimum: f64) -> Self {
        Self::new(self.first + delta, self.last + delta).bounded(full, minimum)
    }

    pub fn follow(self, frame: u32, full: Self) -> Self {
        let frame = f64::from(frame);
        let length = self.extent();
        if frame > self.last {
            Self::new(frame, frame + length).bounded(full, 0.0)
        } else if frame < self.first {
            Self::new(frame - length, frame).bounded(full, 0.0)
        } else {
            self
        }
    }

    pub fn frames(self) -> [u32; 2] {
        [self.first.round() as u32, self.last.round() as u32]
    }
}

#[cfg(test)]
mod tests {
    use super::Range;

    #[test]
    fn hour_timeline_zooms_at_pointer_and_pages_to_adjacent_frame() {
        let full = Range::new(0.0, 86_399.0);
        let anchor = full.at(0.4);
        let zoomed = full.zoom(anchor, 0.0001, full, 40.0);
        assert!((zoomed.at(0.4) - anchor).abs() < 0.0001);
        assert_eq!(zoomed.extent(), 40.0);
        let next = zoomed.last.floor() as u32 + 1;
        assert!(zoomed.follow(next, full).contains(next));
        assert_eq!(zoomed.scroll(-100_000.0, full, 40.0).first, 0.0);
    }
}
