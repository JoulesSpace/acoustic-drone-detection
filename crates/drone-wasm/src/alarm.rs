//! Alarm with hysteresis on the smoothed confidence.
//!
//! `drone_edge::EdgeDetector` clears its alert on the first frame below
//! threshold, which makes a visual alarm flicker on real audio. The demo instead
//! uses two thresholds and two hold counts: the alarm turns on once the smoothed
//! confidence has stayed at or above `on` for `hold_on` frames, and turns off
//! only after it has stayed below `off` for `hold_off` frames. Values between
//! `off` and `on` keep the current state.

/// Two-threshold, two-hold alarm latch.
#[derive(Debug, Clone)]
pub struct Hysteresis {
    on: f32,
    off: f32,
    hold_on: u32,
    hold_off: u32,
    above: u32,
    below: u32,
    active: bool,
}

impl Hysteresis {
    /// `off` is clamped to at most `on`; holds are at least one frame.
    pub fn new(on: f32, off: f32, hold_on: u32, hold_off: u32) -> Self {
        Self {
            on,
            off: off.min(on),
            hold_on: hold_on.max(1),
            hold_off: hold_off.max(1),
            above: 0,
            below: 0,
            active: false,
        }
    }

    /// Feed one smoothed confidence value; returns the alarm state.
    pub fn update(&mut self, value: f32) -> bool {
        if value >= self.on {
            self.above = self.above.saturating_add(1);
        } else {
            self.above = 0;
        }
        if value < self.off {
            self.below = self.below.saturating_add(1);
        } else {
            self.below = 0;
        }
        if !self.active && self.above >= self.hold_on {
            self.active = true;
        } else if self.active && self.below >= self.hold_off {
            self.active = false;
        }
        self.active
    }

    /// Current alarm state.
    pub fn active(&self) -> bool {
        self.active
    }

    /// The on threshold.
    pub fn on(&self) -> f32 {
        self.on
    }

    /// The off threshold.
    pub fn off(&self) -> f32 {
        self.off
    }

    /// Change the thresholds, keeping the current state.
    pub fn set_thresholds(&mut self, on: f32, off: f32) {
        self.on = on;
        self.off = off.min(on);
    }

    /// Back to idle.
    pub fn reset(&mut self) {
        self.above = 0;
        self.below = 0;
        self.active = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_hold_on_consecutive_frames_to_trigger() {
        let mut h = Hysteresis::new(0.6, 0.4, 3, 2);
        assert!(!h.update(0.7));
        assert!(!h.update(0.7));
        assert!(!h.update(0.5)); // dip resets the on counter
        assert!(!h.update(0.7));
        assert!(!h.update(0.7));
        assert!(h.update(0.7));
    }

    #[test]
    fn values_between_thresholds_keep_the_alarm() {
        let mut h = Hysteresis::new(0.6, 0.4, 1, 2);
        assert!(h.update(0.9));
        for _ in 0..20 {
            assert!(h.update(0.5), "the band between off and on must not clear");
        }
        assert!(h.update(0.3)); // first frame below off: still holding
        assert!(!h.update(0.3)); // second: cleared
        for _ in 0..20 {
            assert!(!h.update(0.5), "and must not re-trigger either");
        }
    }

    #[test]
    fn single_dropout_does_not_clear() {
        let mut h = Hysteresis::new(0.6, 0.4, 1, 3);
        h.update(0.9);
        assert!(h.update(0.1));
        assert!(h.update(0.1));
        assert!(h.update(0.9));
        assert!(h.active());
    }

    #[test]
    fn off_is_clamped_to_on() {
        let h = Hysteresis::new(0.5, 0.8, 1, 1);
        assert_eq!(h.off(), 0.5);
    }
}
