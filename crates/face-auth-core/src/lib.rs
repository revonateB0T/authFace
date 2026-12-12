pub mod capture;
pub mod config;
pub mod detector;
pub mod error;
pub mod inference;
pub mod preprocess;
mod scrfd;
pub mod storage;
pub mod user;
pub mod verify;

pub use crate::capture::Camera;
pub use crate::config::FaceAuthConfig;
use crate::capture::{FrameRotation, RotationMode};
use crate::detector::{assess_frame, FaceDetector, FrameQuality};
use crate::error::FaceAuthError;
use crate::inference::FaceEncoder;
use crate::storage::EmbeddingStore;
use crate::verify::verify_embedding;
use anyhow::Result;
use std::time::{Duration, Instant};

/// Progress reporting for the interactive enrolment paths.
///
/// The library never writes to stdout itself — `face-auth` runs under
/// `pam_exec`, where stray output lands on the user's terminal on every
/// `sudo`. Callers that *are* interactive supply a sink.
pub type ProgressFn<'a> = &'a mut dyn FnMut(EnrollProgress);

#[derive(Debug, Clone)]
pub enum EnrollProgress {
    Capturing { captured: usize, wanted: usize, attempt: usize },
    NoContent,
    NoFace,
    Captured { captured: usize, wanted: usize },
}

/// Progress reported while a scan runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScanStatus {
    NoFace,
    FaceDetected,
    FaceMismatch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScanOutcome {
    Match,
    NoMatch,
    Canceled,
}

/// Sleep in short slices so a cancellation is noticed promptly.
/// Returns false if the caller cancelled before the duration elapsed.
fn interruptible_sleep<C>(duration: Duration, should_cancel: &C) -> bool
where
    C: Fn() -> bool,
{
    let deadline = Instant::now() + duration;
    loop {
        if should_cancel() {
            return false;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return true;
        }
        std::thread::sleep(remaining.min(Duration::from_millis(25)));
    }
}

/// Treat an unusable but detected face (cropped at the frame edge, landmarks
/// too close) as "no face this frame" rather than aborting the scan.
fn usable_scan_frame(
    result: Result<Option<crate::capture::IrFrame>>,
) -> Result<Option<crate::capture::IrFrame>> {
    match result {
        Err(error) if error.is::<scrfd::UnusableFaceFrame>() => {
            tracing::debug!(error = %error, "skipping unusable face frame");
            Ok(None)
        }
        result => result,
    }
}

pub struct FaceAuth {
    config: FaceAuthConfig,
    encoder: FaceEncoder,
    detector: FaceDetector,
    rotation_mode: RotationMode,
    preferred_rotation: Option<FrameRotation>,
}

impl FaceAuth {
    pub fn new(config: FaceAuthConfig) -> Result<Self> {
        config.validate()?;
        let rotation_mode = config.rotation()?;
        let encoder = FaceEncoder::new(&config.model_path())?;
        let detector = FaceDetector::from_config(&config, config.detector_threshold())?;
        Ok(Self {
            config,
            encoder,
            detector,
            rotation_mode,
            preferred_rotation: None,
        })
    }

    pub fn config(&self) -> &FaceAuthConfig {
        &self.config
    }

    /// Single-shot verification. Used by the settings GUI's test button; the
    /// PAM path uses [`FaceAuth::authenticate_scan`].
    pub fn authenticate_once(&mut self, user: &str) -> Result<bool> {
        let t0 = Instant::now();
        let store = EmbeddingStore::load(user, &self.config.embeddings_dir())?;
        tracing::debug!(elapsed = ?t0.elapsed(), "store loaded");

        let t1 = Instant::now();
        let frame = crate::capture::capture_ir_frame(
            &self.config.device(),
            self.config.capture_timeout_ms(),
        )?;
        tracing::debug!(elapsed = ?t1.elapsed(), "frame captured");

        let quality = assess_frame(&frame);
        if quality != FrameQuality::Ok {
            tracing::debug!(%quality, "frame rejected before inference");
            return Err(FaceAuthError::NoFaceDetected.into());
        }

        let mut frame = frame;
        crate::preprocess::histogram_equalize(&mut frame);

        let Some(frame) = self.detector.prepare_with_rotation(
            &frame,
            self.rotation_mode,
            &mut self.preferred_rotation,
        )? else {
            return Err(FaceAuthError::NoFaceDetected.into());
        };

        let input = crate::preprocess::preprocess_ir_frame(&frame)?;
        let embedding = self.encoder.encode(input.view())?;
        tracing::debug!(elapsed = ?t0.elapsed(), "authenticate_once complete");

        verify_embedding(&embedding, &store, self.config.threshold())
    }

    /// Keep capturing until a frame matches or the scan window closes.
    pub fn authenticate_scan(
        &mut self,
        user: &str,
        duration_ms: u64,
        interval_ms: u64,
    ) -> Result<bool> {
        Ok(matches!(
            self.authenticate_scan_with_control(
                user,
                duration_ms,
                interval_ms,
                || false,
                |_| {},
            )?,
            ScanOutcome::Match
        ))
    }

    /// Like [`FaceAuth::authenticate_scan`], but cancellable and with progress
    /// reporting for the daemon's lock-screen indicator.
    pub fn authenticate_scan_with_control<C, S>(
        &mut self,
        user: &str,
        duration_ms: u64,
        interval_ms: u64,
        should_cancel: C,
        mut report_status: S,
    ) -> Result<ScanOutcome>
    where
        C: Fn() -> bool,
        S: FnMut(ScanStatus),
    {
        if should_cancel() {
            return Ok(ScanOutcome::Canceled);
        }

        let t0 = Instant::now();
        let store = EmbeddingStore::load(user, &self.config.embeddings_dir())?;
        tracing::debug!(elapsed = ?t0.elapsed(), "store loaded");

        if should_cancel() {
            return Ok(ScanOutcome::Canceled);
        }
        let mut cam = Camera::open(&self.config.device())?;
        tracing::debug!(elapsed = ?t0.elapsed(), "camera open");

        let deadline = Instant::now() + Duration::from_millis(duration_ms);
        let mut frame_num: usize = 0;
        let mut consecutive_errors = 0u32;
        let mut last_reject: Option<FrameQuality> = None;

        // Wait out the remainder of the interval without overrunning the window,
        // returning false as soon as a cancellation arrives.
        let nap = |deadline: Instant| -> bool {
            let sleep = Duration::from_millis(interval_ms)
                .min(deadline.saturating_duration_since(Instant::now()));
            interruptible_sleep(sleep, &should_cancel)
        };

        loop {
            if should_cancel() {
                return Ok(ScanOutcome::Canceled);
            }
            if Instant::now() >= deadline {
                // If nothing ever reached the detector, say why: "no match" and
                // "the illuminator never fired" need very different fixes.
                match last_reject {
                    Some(q) => tracing::debug!(
                        frames = frame_num,
                        "scan window elapsed; no frame passed quality checks — last: {q}"
                    ),
                    None => tracing::debug!(frames = frame_num, "scan window elapsed without a match"),
                }
                return Ok(ScanOutcome::NoMatch);
            }

            frame_num += 1;
            let frame = match cam.capture_illuminated_frame(self.config.capture_timeout_ms()) {
                Ok(f) => {
                    consecutive_errors = 0;
                    f
                }
                Err(e) => {
                    consecutive_errors += 1;
                    tracing::warn!(frame = frame_num, error = %e, "capture failed");
                    if consecutive_errors >= 3 {
                        return Err(e);
                    }
                    if !nap(deadline) {
                        return Ok(ScanOutcome::Canceled);
                    }
                    continue;
                }
            };

            let quality = assess_frame(&frame);
            if quality != FrameQuality::Ok {
                tracing::trace!(frame = frame_num, %quality, "frame rejected");
                last_reject = Some(quality);
                report_status(ScanStatus::NoFace);
                if !nap(deadline) {
                    return Ok(ScanOutcome::Canceled);
                }
                continue;
            }

            let mut frame = frame;
            crate::preprocess::histogram_equalize(&mut frame);

            let Some(frame) = usable_scan_frame(self.detector.prepare_with_rotation(
                &frame,
                self.rotation_mode,
                &mut self.preferred_rotation,
            ))? else {
                report_status(ScanStatus::NoFace);
                if !nap(deadline) {
                    return Ok(ScanOutcome::Canceled);
                }
                continue;
            };
            report_status(ScanStatus::FaceDetected);

            let input = crate::preprocess::preprocess_ir_frame(&frame)?;
            let embedding = self.encoder.encode(input.view())?;

            if should_cancel() {
                return Ok(ScanOutcome::Canceled);
            }

            if verify_embedding(&embedding, &store, self.config.threshold())? {
                tracing::debug!(frame = frame_num, elapsed = ?t0.elapsed(), "match");
                return Ok(ScanOutcome::Match);
            }
            report_status(ScanStatus::FaceMismatch);

            if !nap(deadline) {
                return Ok(ScanOutcome::Canceled);
            }
        }
    }

    fn capture_embeddings(
        &mut self,
        cam: &mut Camera,
        store: &mut EmbeddingStore,
        frames: usize,
        interval_ms: u64,
        progress: ProgressFn<'_>,
    ) -> Result<()> {
        let mut captured = 0usize;
        let mut attempts = 0usize;
        let max_attempts = frames.saturating_mul(3);
        let before = store.embeddings.len();
        let mut last_reject: Option<FrameQuality> = None;

        while captured < frames && attempts < max_attempts {
            attempts += 1;
            progress(EnrollProgress::Capturing { captured, wanted: frames, attempt: attempts });

            let frame = cam.capture_illuminated_frame(self.config.capture_timeout_ms())?;

            let quality = assess_frame(&frame);
            if quality != FrameQuality::Ok {
                last_reject = Some(quality);
                progress(EnrollProgress::NoContent);
                std::thread::sleep(Duration::from_millis(interval_ms));
                continue;
            }

            let mut frame = frame;
            crate::preprocess::histogram_equalize(&mut frame);

            let Some(frame) = self.detector.prepare_with_rotation(
                &frame,
                self.rotation_mode,
                &mut self.preferred_rotation,
            )? else {
                progress(EnrollProgress::NoFace);
                std::thread::sleep(Duration::from_millis(interval_ms));
                continue;
            };

            let input = crate::preprocess::preprocess_ir_frame(&frame)?;
            let embedding = self.encoder.encode(input.view())?;
            store.add_embedding(embedding);
            captured += 1;
            progress(EnrollProgress::Captured { captured, wanted: frames });

            if captured < frames {
                std::thread::sleep(Duration::from_millis(interval_ms));
            }
        }

        // Check what *this* run produced. Testing the whole store would let an
        // append silently succeed having captured nothing.
        if store.embeddings.len() == before {
            match last_reject {
                Some(q) => anyhow::bail!(
                    "no usable frame in {} attempts: {}\n\
                     Run `cargo run --example frame-stats` to see what the sensor is \
                     delivering.",
                    attempts,
                    q
                ),
                None => anyhow::bail!(
                    "no face detected in any of {} attempts — check the camera is the IR \
                     sensor and that your face is lit and in frame",
                    attempts
                ),
            }
        }

        Ok(())
    }

    /// Replace the user's enrolled embeddings.
    pub fn enroll(
        &mut self,
        user: &str,
        frames: usize,
        interval_ms: u64,
        progress: ProgressFn<'_>,
    ) -> Result<usize> {
        let mut store = EmbeddingStore::default();
        let mut cam = Camera::open(&self.config.device())?;
        self.capture_embeddings(&mut cam, &mut store, frames, interval_ms, progress)?;

        let saved = store.embeddings.len();
        store.save(user, &self.config.embeddings_dir())?;
        Ok(saved)
    }

    /// Append to the user's enrolled embeddings, improving coverage across
    /// lighting and angles.
    pub fn enroll_append(
        &mut self,
        user: &str,
        frames: usize,
        interval_ms: u64,
        progress: ProgressFn<'_>,
    ) -> Result<(usize, usize)> {
        let mut store = match EmbeddingStore::load(user, &self.config.embeddings_dir()) {
            Ok(s) => s,
            // Only "nothing enrolled yet" starts from empty. Any other error
            // (corrupt or unreadable file) must not silently discard what is
            // already there — saving would overwrite it.
            Err(e) if matches!(e.downcast_ref::<FaceAuthError>(), Some(FaceAuthError::NoEmbeddings)) => {
                EmbeddingStore::default()
            }
            Err(e) => return Err(e.context("refusing to append: existing embeddings unreadable")),
        };

        let existing = store.embeddings.len();
        let mut cam = Camera::open(&self.config.device())?;
        self.capture_embeddings(&mut cam, &mut store, frames, interval_ms, progress)?;

        let total = store.embeddings.len();
        store.save(user, &self.config.embeddings_dir())?;
        Ok((total - existing, total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_are_sane() {
        let config = FaceAuthConfig::default();
        assert_eq!(config.threshold(), 0.6);
        assert_eq!(
            config.rotation().unwrap(),
            RotationMode::Fixed(FrameRotation::Normal)
        );
        assert!(config.validate().is_ok());
    }
}
