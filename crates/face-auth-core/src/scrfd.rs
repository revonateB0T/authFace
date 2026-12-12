use anyhow::{ensure, Context};
use image::{ImageBuffer, Luma};
use ort::{session::Session, value::Tensor};
use std::sync::OnceLock;

use crate::capture::IrFrame;

const INPUT: usize = 320;
const STRIDES: [usize; 3] = [8, 16, 32];
static ENVIRONMENT: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
// InsightFace's standard ArcFace 112-pixel five-point template.
const TARGET: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

#[derive(Debug, thiserror::Error)]
pub(crate) enum UnusableFaceFrame {
    #[error("move the whole face into the frame")]
    Incomplete,
    #[error("face landmarks are not finite")]
    NonFinite,
    #[error("face landmarks are too close together")]
    TooSmall,
    #[error("cannot align the face landmarks")]
    Degenerate,
}

pub(crate) struct Scrfd {
    model: Session,
    threshold: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct Face {
    pub score: f32,
    bounds: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
}

fn validate_frame(frame: &IrFrame) -> anyhow::Result<()> {
    ensure!(
        frame.width > 0 && frame.height > 0,
        "camera frame has invalid dimensions"
    );
    ensure!(
        (frame.width as usize).checked_mul(frame.height as usize) == Some(frame.data.len()),
        "camera frame data is incomplete"
    );
    Ok(())
}

impl Scrfd {
    pub fn new(model_path: &str, threshold: f32) -> anyhow::Result<Self> {
        ensure!(
            threshold.is_finite() && threshold > 0.0 && threshold <= 1.0,
            "invalid face detection threshold"
        );
        // The path is fixed on purpose: this runs as root, and letting an
        // environment variable choose a shared object would hand any caller
        // code execution.
        let initialize = || -> anyhow::Result<ort::environment::Environment> {
            let library = "/usr/lib/libonnxruntime.so".to_owned();
            let environment = ort::init_from(library)?
                .with_name("AuthFace")
                .with_telemetry(false)
                .build()?;
            environment.set_log_level(ort::logging::LogLevel::Error);
            Ok(environment)
        };
        let environment = ENVIRONMENT
            .get_or_init(|| initialize().map_err(|error| error.to_string()))
            .as_ref()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let model = Session::builder(environment)?
            .with_intra_threads(1)
            .map_err(|error| anyhow::anyhow!("cannot configure ONNX Runtime: {error}"))?
            .commit_from_file(model_path)?;
        ensure!(
            model.inputs().len() == 1 && model.outputs().len() == 9,
            "SCRFD model must expose five-point landmark outputs"
        );
        Ok(Self { model, threshold })
    }

    pub fn detect(&mut self, frame: &IrFrame) -> anyhow::Result<Vec<Face>> {
        validate_frame(frame)?;
        let source: ImageBuffer<Luma<u16>, _> =
            ImageBuffer::from_raw(frame.width, frame.height, frame.data.clone())
                .context("camera frame has invalid dimensions")?;
        let scale = INPUT as f64 / f64::from(frame.width.max(frame.height));
        let width = (f64::from(frame.width) * scale)
            .round()
            .clamp(1.0, INPUT as f64) as u32;
        let height = (f64::from(frame.height) * scale)
            .round()
            .clamp(1.0, INPUT as f64) as u32;
        let resized = image::imageops::resize(
            &source,
            width,
            height,
            image::imageops::FilterType::Triangle,
        );
        let mut input = vec![-127.5 / 128.0; 3 * INPUT * INPUT];
        for (x, y, pixel) in resized.enumerate_pixels() {
            let value = (f32::from(pixel.0[0]) / 257.0 - 127.5) / 128.0;
            for channel in 0..3 {
                input[channel * INPUT * INPUT + y as usize * INPUT + x as usize] = value;
            }
        }
        let input = Tensor::from_array(([1, 3, INPUT, INPUT], input.into_boxed_slice()))?;
        let output = self.model.run(ort::inputs![input])?;
        ensure!(output.len() == 9, "unexpected SCRFD output count");
        let sx = width as f32 / frame.width as f32;
        let sy = height as f32 / frame.height as f32;
        let mut faces = Vec::new();
        for (level, stride) in STRIDES.into_iter().enumerate() {
            let grid = INPUT / stride;
            let count = grid * grid * 2;
            let (score_shape, scores) = output[level].try_extract_tensor::<f32>()?;
            let (box_shape, boxes) = output[level + 3].try_extract_tensor::<f32>()?;
            let (point_shape, points) = output[level + 6].try_extract_tensor::<f32>()?;
            for (shape, columns) in [(score_shape, 1), (box_shape, 4), (point_shape, 10)] {
                let count = count as i64;
                ensure!(
                    **shape == [count, columns] || **shape == [1, count, columns],
                    "unexpected SCRFD output shape: {shape:?}"
                );
            }
            for (index, &score) in scores.iter().enumerate() {
                if !score.is_finite() || score < self.threshold {
                    continue;
                }
                let stride = stride as f32;
                let cx = ((index / 2) % grid) as f32 * stride;
                let cy = ((index / 2) / grid) as f32 * stride;
                let distances = &boxes[index * 4..index * 4 + 4];
                if !distances.iter().all(|v| v.is_finite() && *v >= 0.0) {
                    continue;
                }
                let bounds = [
                    (cx - distances[0] * stride) / sx,
                    (cy - distances[1] * stride) / sy,
                    (cx + distances[2] * stride) / sx,
                    (cy + distances[3] * stride) / sy,
                ];
                if bounds[2] <= bounds[0] || bounds[3] <= bounds[1] {
                    continue;
                }
                let mut landmarks = [[0.0; 2]; 5];
                for (i, point) in landmarks.iter_mut().enumerate() {
                    point[0] = (cx + points[index * 10 + i * 2] * stride) / sx;
                    point[1] = (cy + points[index * 10 + i * 2 + 1] * stride) / sy;
                }
                if landmarks.iter().flatten().all(|v| v.is_finite()) {
                    faces.push(Face {
                        score,
                        bounds,
                        landmarks,
                    });
                }
            }
        }
        Ok(suppress_overlaps(faces))
    }
}

fn suppress_overlaps(mut faces: Vec<Face>) -> Vec<Face> {
    faces.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Face> = Vec::new();
    for face in faces {
        if kept
            .iter()
            .all(|other| overlap(&face.bounds, &other.bounds) <= 0.4)
        {
            kept.push(face);
        }
    }
    kept
}

fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: &[f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    intersection / (area(a) + area(b) - intersection).max(f32::EPSILON)
}

fn similarity(points: &[[f32; 2]; 5]) -> anyhow::Result<[f64; 4]> {
    ensure!(
        points.iter().flatten().all(|v| v.is_finite()),
        UnusableFaceFrame::NonFinite
    );
    let eye_distance = (points[1][0] - points[0][0]).hypot(points[1][1] - points[0][1]);
    ensure!(eye_distance >= 2.0, UnusableFaceFrame::TooSmall);
    let mean = |points: &[[f32; 2]; 5], axis: usize| {
        points.iter().map(|p| f64::from(p[axis])).sum::<f64>() / 5.0
    };
    let (sx, sy) = (mean(points, 0), mean(points, 1));
    let (dx, dy) = (mean(&TARGET, 0), mean(&TARGET, 1));
    let (mut a, mut b, mut denominator) = (0.0, 0.0, 0.0);
    for (source, target) in points.iter().zip(TARGET) {
        let (x, y) = (f64::from(source[0]) - sx, f64::from(source[1]) - sy);
        let (u, v) = (f64::from(target[0]) - dx, f64::from(target[1]) - dy);
        a += x * u + y * v;
        b += x * v - y * u;
        denominator += x * x + y * y;
    }
    ensure!(denominator > f64::EPSILON, UnusableFaceFrame::Degenerate);
    a /= denominator;
    b /= denominator;
    ensure!(
        a.is_finite() && b.is_finite() && a * a + b * b > f64::EPSILON,
        UnusableFaceFrame::Degenerate
    );
    Ok([a, b, dx - a * sx + b * sy, dy - b * sx - a * sy])
}

pub(crate) fn align(frame: &IrFrame, points: &[[f32; 2]; 5]) -> anyhow::Result<IrFrame> {
    validate_frame(frame)?;
    ensure!(
        points.iter().all(|p| p[0] >= 0.0
            && p[0] < frame.width as f32
            && p[1] >= 0.0
            && p[1] < frame.height as f32),
        UnusableFaceFrame::Incomplete
    );
    let [a, b, tx, ty] = similarity(points)?;
    let determinant = a * a + b * b;
    let pixel = |x: i64, y: i64| -> f64 {
        if x < 0 || y < 0 || x >= i64::from(frame.width) || y >= i64::from(frame.height) {
            0.0
        } else {
            f64::from(frame.data[y as usize * frame.width as usize + x as usize])
        }
    };
    let mut data = Vec::with_capacity(112 * 112);
    for y in 0..112 {
        for x in 0..112 {
            let (u, v) = (f64::from(x) - tx, f64::from(y) - ty);
            let sx = (a * u + b * v) / determinant;
            let sy = (-b * u + a * v) / determinant;
            let (x0, y0) = (sx.floor() as i64, sy.floor() as i64);
            let (fx, fy) = (sx - x0 as f64, sy - y0 as f64);
            let value = pixel(x0, y0) * (1.0 - fx) * (1.0 - fy)
                + pixel(x0 + 1, y0) * fx * (1.0 - fy)
                + pixel(x0, y0 + 1) * (1.0 - fx) * fy
                + pixel(x0 + 1, y0 + 1) * fx * fy;
            data.push(value.round().clamp(0.0, 65535.0) as u16);
        }
    }
    Ok(IrFrame {
        data,
        width: 112,
        height: 112,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_preserves_identity_and_recovers_similarity() {
        let frame = IrFrame {
            width: 112,
            height: 112,
            data: (0..112 * 112).map(|i| (i * 4) as u16).collect(),
        };
        assert_eq!(align(&frame, &TARGET).unwrap().data, frame.data);
        let (scale, angle, tx, ty) = (1.7_f64, 0.3_f64, 20.0, 10.0);
        let (a, b) = (scale * angle.cos(), scale * angle.sin());
        let points = TARGET.map(|[x, y]| {
            [
                (a * f64::from(x) - b * f64::from(y) + tx) as f32,
                (b * f64::from(x) + a * f64::from(y) + ty) as f32,
            ]
        });
        let [ia, ib, itx, ity] = similarity(&points).unwrap();
        for ([x, y], [u, v]) in points.into_iter().zip(TARGET) {
            assert!((ia * f64::from(x) - ib * f64::from(y) + itx - f64::from(u)).abs() < 0.001);
            assert!((ib * f64::from(x) + ia * f64::from(y) + ity - f64::from(v)).abs() < 0.001);
        }
        assert!(similarity(&[[0.0; 2]; 5]).is_err());
        assert!(similarity(&[[f32::NAN; 2]; 5]).is_err());
        assert!(align(
            &IrFrame {
                data: vec![],
                ..frame
            },
            &TARGET
        )
        .is_err());
    }

    #[test]
    fn scan_skips_only_unusable_face_frames() {
        let frame = IrFrame {
            width: 112,
            height: 112,
            data: vec![1000; 112 * 112],
        };
        for point in [
            [-1.0, 50.0],
            [112.0, 50.0],
            [40.0, -1.0],
            [40.0, 112.0],
            [f32::NAN, 50.0],
            [f32::INFINITY, 50.0],
        ] {
            let mut points = TARGET;
            points[0] = point;
            let error = align(&frame, &points).err().expect("invalid landmarks");
            assert!(error.is::<UnusableFaceFrame>());
            assert!(crate::usable_scan_frame(Err(error)).unwrap().is_none());
        }
        let degenerate = align(&frame, &[[50.0; 2]; 5]);
        assert!(crate::usable_scan_frame(degenerate.map(Some))
            .unwrap()
            .is_none());
        assert!(crate::usable_scan_frame(Ok(None)).unwrap().is_none());
        let valid = crate::usable_scan_frame(align(&frame, &TARGET).map(Some))
            .unwrap()
            .unwrap();
        assert_eq!(valid.data, frame.data);
        let invalid_frame = IrFrame {
            data: vec![],
            ..frame
        };
        assert!(crate::usable_scan_frame(align(&invalid_frame, &TARGET).map(Some)).is_err());
        for error in [
            anyhow::anyhow!(std::io::Error::from_raw_os_error(5)),
            anyhow::anyhow!("model inference failed"),
            anyhow::anyhow!("multiple faces in frame; face the camera alone"),
        ] {
            assert!(crate::usable_scan_frame(Err(error)).is_err());
        }
    }

    #[test]
    fn nms_retains_distinct_faces_and_suppresses_duplicates() {
        let face = |score, bounds| Face {
            score,
            bounds,
            landmarks: TARGET,
        };
        let faces = suppress_overlaps(vec![
            face(0.7, [1.0, 1.0, 31.0, 31.0]),
            face(0.9, [0.0, 0.0, 30.0, 30.0]),
            face(0.8, [100.0, 0.0, 130.0, 30.0]),
        ]);
        assert_eq!(faces.len(), 2);
        assert_eq!(faces[0].score, 0.9);
        assert_eq!(faces[1].score, 0.8);
    }
}
