use std::time::Duration;

use gpui::Transformation;

/// Cap continuous spinner/pulse animations at 30 FPS so high-refresh displays
/// (e.g. 240 Hz) do not submit full-scene GPU presents every 4 ms for small
/// loading indicators.
pub(crate) const ROTATION_ANIMATION_MAX_FPS: f32 = 30.0;

/// A trait for components that can be transformed.
pub trait Transformable {
    /// Sets the transformation for the element.
    fn transform(self, transformation: Transformation) -> Self;

    /// Rotates the element continuously, one full turn per `period`, using
    /// [`gpui::TimedTransformation::rotation`].
    fn animate_rotation(self, period: Duration) -> Self;
}
