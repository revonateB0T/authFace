use nix::fcntl::{open, OFlag};
use nix::sys::stat::Mode;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use libc::{c_void, mmap, munmap, pollfd, PROT_READ, MAP_SHARED, MAP_FAILED, POLLIN};
use anyhow::Result;

// Correct ioctl numbers from kernel headers (x86_64)
// NOTE: This module is x86_64-only. ioctl numbers and struct layouts are ABI-dependent.
// For ARM/aarch64 support, replace with the `v4l` or `v4l2-sys` crates.
const VIDIOC_G_FMT: u64 = 0xc0d05604;
const VIDIOC_S_FMT: u64 = 0xc0d05605;
const VIDIOC_REQBUFS: u64 = 0xc0145608;
const VIDIOC_QUERYBUF: u64 = 0xc0585609;
const VIDIOC_QBUF: u64 = 0xc058560f;
const VIDIOC_DQBUF: u64 = 0xc0585611;
const VIDIOC_STREAMON: u64 = 0x40045612;
const VIDIOC_STREAMOFF: u64 = 0x40045613;

const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
const V4L2_MEMORY_MMAP: u32 = 1;

/// v4l2_fourcc('G','R','E','Y') — 8-bit greyscale, what Windows Hello IR
/// sensors expose.
const V4L2_PIX_FMT_GREY: u32 = 0x5945_5247;

/// v4l2_fourcc('Y','U','Y','V') — packed 4:2:2, the raw format ordinary UVC
/// webcams offer. Only the luma bytes are used.
const V4L2_PIX_FMT_YUYV: u32 = 0x5659_5559;

/// Geometry requested when an RGB webcam has to be switched off MJPEG.
const RGB_FALLBACK_WIDTH: u32 = 640;
const RGB_FALLBACK_HEIGHT: u32 = 480;

/// Refuse implausible geometry from `G_FMT` before it sizes an allocation.
const MAX_DIMENSION: u32 = 8192;

/// Buffers to request from the driver.
///
/// One is not enough. Between `DQBUF` and the following `QBUF` the driver has
/// nowhere to put an incoming frame, so it drops it — which means two
/// successive captures are not necessarily adjacent frames. On a sensor that
/// strobes its illuminator on alternate frames, that makes the phase of what
/// you get unpredictable, and "take the brighter of two" can hand back two
/// unlit frames in a row. A small ring keeps a buffer queued at all times.
const BUFFER_COUNT: u32 = 4;

// Kernel struct v4l2_format: type(4) + padding(4) + union raw_data[200] = 208 bytes
#[repr(C)]
struct v4l2_format {
    type_: u32,
    _pad: [u8; 4],
    raw: [u8; 200],
}

fn make_v4l2_format(type_: u32, width: u32, height: u32, pixelformat: u32) -> v4l2_format {
    let mut fmt = v4l2_format {
        type_,
        _pad: [0; 4],
        raw: [0; 200],
    };
    let pix: &mut v4l2_pix_format = unsafe { &mut *(fmt.raw.as_mut_ptr() as *mut v4l2_pix_format) };
    pix.width = width;
    pix.height = height;
    pix.pixelformat = pixelformat;
    fmt
}

fn read_pix_format(fmt: &v4l2_format) -> (u32, u32, u32, u32) {
    let pix: &v4l2_pix_format = unsafe { &*(fmt.raw.as_ptr() as *const v4l2_pix_format) };
    (pix.width, pix.height, pix.pixelformat, pix.bytesperline)
}

/// Convert one driver buffer into 8-bit samples widened to u16.
///
/// GREY rows carry one luma byte per pixel; YUYV rows carry Y0 U Y1 V, so
/// every second byte is luma. `stride` may be larger than the row itself.
fn frame_from_bytes(
    format: PixelFormat,
    width: u32,
    height: u32,
    stride: usize,
    bytes: &[u8],
) -> Result<Vec<u16>> {
    let width = width as usize;
    let height = height as usize;
    let row_bytes = match format {
        PixelFormat::Grey => width,
        PixelFormat::Yuyv => width * 2,
    };
    if stride < row_bytes {
        anyhow::bail!("row stride {stride} is too short for {width} pixels in {format:?}");
    }
    let needed = stride
        .checked_mul(height)
        .ok_or_else(|| anyhow::anyhow!("frame size overflows"))?;
    if bytes.len() < needed {
        anyhow::bail!(
            "short frame: got {} bytes, expected at least {} for {}x{} {:?}",
            bytes.len(),
            needed,
            width,
            height,
            format
        );
    }

    let mut data = Vec::with_capacity(width * height);
    for y in 0..height {
        let start = y * stride;
        let row = &bytes[start..start + row_bytes];
        match format {
            PixelFormat::Grey => data.extend(row.iter().map(|&b| (b as u16) * 257)),
            PixelFormat::Yuyv => {
                data.extend(row.chunks_exact(2).map(|pair| (pair[0] as u16) * 257));
            }
        }
    }
    Ok(data)
}

#[repr(C)]
struct v4l2_pix_format {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    priv_: u32,
    flags: u32,
    ycbcr_enc: u32,
    quantization: u32,
    xfer_func: u32,
}

#[repr(C)]
struct v4l2_requestbuffers {
    count: u32,
    type_: u32,
    memory: u32,
    reserved: [u32; 2],
}

// Kernel struct v4l2_buffer: 88 bytes
#[repr(C)]
struct v4l2_buffer {
    index: u32,
    type_: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    timestamp: [i64; 2],      // struct timeval
    timecode: [u32; 4],       // struct v4l2_timecode: type, flags, frames, seconds, minutes, hours, userbits[4] → packed as 4 u32
    sequence: u32,
    memory: u32,
    m: u64,                   // union { offset, userptr, planes, fd }
    length: u32,
    reserved2: u32,
    reserved: u32,
}

pub struct IrFrame {
    pub data: Vec<u16>,
    pub width: u32,
    pub height: u32,
}

/// How the sensor is mounted relative to the user's face.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameRotation {
    Normal,
    Clockwise90,
    Rotate180,
    Clockwise270,
}

impl FrameRotation {
    pub const ALL: [Self; 4] = [
        Self::Normal,
        Self::Clockwise90,
        Self::Clockwise270,
        Self::Rotate180,
    ];

    pub fn degrees(self) -> u16 {
        match self {
            Self::Normal => 0,
            Self::Clockwise90 => 90,
            Self::Rotate180 => 180,
            Self::Clockwise270 => 270,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RotationMode {
    Auto,
    Fixed(FrameRotation),
}

impl IrFrame {
    /// Mean sample value, 0.0–65535.0. Accumulated in f64 because a 640x400
    /// frame sums a quarter of a million terms.
    pub fn mean_intensity(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().map(|&v| v as f64).sum::<f64>() / self.data.len() as f64
    }

    /// Rotate the frame clockwise, swapping the axes for quarter turns.
    pub fn rotated(&self, rotation: FrameRotation) -> Self {
        if rotation == FrameRotation::Normal {
            return Self {
                data: self.data.clone(),
                width: self.width,
                height: self.height,
            };
        }

        let width = self.width as usize;
        let height = self.height as usize;
        let (new_width, new_height) = match rotation {
            FrameRotation::Normal | FrameRotation::Rotate180 => (width, height),
            FrameRotation::Clockwise90 | FrameRotation::Clockwise270 => (height, width),
        };
        let mut data = vec![0; new_width * new_height];

        for y in 0..height {
            for x in 0..width {
                let Some(&pixel) = self.data.get(y * width + x) else {
                    continue;
                };
                let (new_x, new_y) = match rotation {
                    FrameRotation::Normal => (x, y),
                    FrameRotation::Clockwise90 => (height - 1 - y, x),
                    FrameRotation::Rotate180 => (width - 1 - x, height - 1 - y),
                    FrameRotation::Clockwise270 => (y, width - 1 - x),
                };
                data[new_y * new_width + new_x] = pixel;
            }
        }

        Self {
            data,
            width: new_width as u32,
            height: new_height as u32,
        }
    }
}

/// One mmap'd capture buffer.
struct MappedBuffer {
    ptr: *mut c_void,
    length: usize,
}

pub struct Camera {
    fd: OwnedFd,
    buffers: Vec<MappedBuffer>,
    width: u32,
    height: u32,
    format: PixelFormat,
    bytes_per_line: usize,
    stream_on: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PixelFormat {
    Grey,
    Yuyv,
}

unsafe impl Send for Camera {}

impl Camera {
    pub fn open(device_path: &str) -> Result<Self> {
        let fd = open(device_path, OFlag::O_RDWR, Mode::empty())
            .map_err(|e| anyhow::anyhow!("Failed to open {}: {}", device_path, e))?;
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };

        // Query the current format first: VIDIOC_S_FMT triggers sensor init on
        // IR cameras (~2 s delay), and they already come up as GREY. Only
        // ordinary webcams, which usually default to MJPEG, are switched to
        // raw YUYV.
        let mut fmt = make_v4l2_format(V4L2_BUF_TYPE_VIDEO_CAPTURE, 0, 0, 0);
        ioctl(fd.as_raw_fd(), VIDIOC_G_FMT, &mut fmt as *mut _ as *mut c_void)?;
        let (mut width, mut height, mut pixelformat, mut bytes_per_line) = read_pix_format(&fmt);

        if pixelformat != V4L2_PIX_FMT_GREY && pixelformat != V4L2_PIX_FMT_YUYV {
            let mut requested = make_v4l2_format(
                V4L2_BUF_TYPE_VIDEO_CAPTURE,
                RGB_FALLBACK_WIDTH,
                RGB_FALLBACK_HEIGHT,
                V4L2_PIX_FMT_YUYV,
            );
            if ioctl(
                fd.as_raw_fd(),
                VIDIOC_S_FMT,
                &mut requested as *mut _ as *mut c_void,
            )
            .is_ok()
            {
                ioctl(fd.as_raw_fd(), VIDIOC_G_FMT, &mut fmt as *mut _ as *mut c_void)?;
                (width, height, pixelformat, bytes_per_line) = read_pix_format(&fmt);
            }
        }

        let format = match pixelformat {
            V4L2_PIX_FMT_GREY => PixelFormat::Grey,
            V4L2_PIX_FMT_YUYV => PixelFormat::Yuyv,
            _ => {
                let fourcc: String = pixelformat
                    .to_le_bytes()
                    .iter()
                    .map(|&b| if b.is_ascii_graphic() { b as char } else { '?' })
                    .collect();
                return Err(anyhow::anyhow!(
                    "{} reports pixel format '{}' ({:#010x}); this tool requires GREY \
                     (IR sensor) or YUYV (RGB webcam)",
                    device_path,
                    fourcc,
                    pixelformat
                ));
            }
        };

        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(anyhow::anyhow!(
                "{} reports implausible frame geometry {}x{}",
                device_path,
                width,
                height
            ));
        }

        let minimum_stride = match format {
            PixelFormat::Grey => width as usize,
            PixelFormat::Yuyv => width as usize * 2,
        };
        let bytes_per_line = if bytes_per_line == 0 {
            minimum_stride
        } else {
            bytes_per_line as usize
        };
        if bytes_per_line < minimum_stride {
            let fourcc: String = pixelformat
                .to_le_bytes()
                .iter()
                .map(|&b| if b.is_ascii_graphic() { b as char } else { '?' })
                .collect();
            return Err(anyhow::anyhow!(
                "{} reports a row stride of {} bytes, too short for {}x{} format '{}'",
                device_path,
                bytes_per_line,
                width,
                height,
                fourcc
            ));
        }

        let mut reqbuf = v4l2_requestbuffers {
            count: BUFFER_COUNT,
            type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
            memory: V4L2_MEMORY_MMAP,
            reserved: [0, 0],
        };
        ioctl(fd.as_raw_fd(), VIDIOC_REQBUFS, &mut reqbuf as *mut _ as *mut c_void)?;
        if reqbuf.count == 0 {
            return Err(anyhow::anyhow!("{} allocated no capture buffers", device_path));
        }

        // The driver may grant fewer buffers than requested; honour what it says.
        let mut buffers: Vec<MappedBuffer> = Vec::with_capacity(reqbuf.count as usize);
        for index in 0..reqbuf.count {
            let mut buf = v4l2_buffer {
                index,
                type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                memory: V4L2_MEMORY_MMAP,
                ..unsafe { std::mem::zeroed() }
            };
            ioctl(fd.as_raw_fd(), VIDIOC_QUERYBUF, &mut buf as *mut _ as *mut c_void)?;

            let length = buf.length as usize;
            let offset = buf.m as libc::off_t;
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    length,
                    PROT_READ,
                    MAP_SHARED,
                    fd.as_raw_fd(),
                    offset,
                )
            };
            if ptr == MAP_FAILED {
                // Unmap whatever succeeded before giving up.
                for b in &buffers {
                    unsafe { munmap(b.ptr, b.length) };
                }
                return Err(anyhow::anyhow!("mmap failed for buffer {index}"));
            }
            buffers.push(MappedBuffer { ptr, length });
        }

        Ok(Self {
            fd,
            buffers,
            width,
            height,
            format,
            bytes_per_line,
            stream_on: false,
        })
    }

    pub fn capture_frame(&mut self, timeout_ms: i32) -> Result<IrFrame> {
        if !self.stream_on {
            // Queue every buffer before streaming, so the driver always has
            // somewhere to write and never has to drop a frame.
            for index in 0..self.buffers.len() as u32 {
                let buf = v4l2_buffer {
                    index,
                    type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
                    memory: V4L2_MEMORY_MMAP,
                    ..unsafe { std::mem::zeroed() }
                };
                ioctl(self.fd.as_raw_fd(), VIDIOC_QBUF, &buf as *const _ as *mut c_void)?;
            }
            let stream_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            ioctl(self.fd.as_raw_fd(), VIDIOC_STREAMON, &stream_type as *const _ as *mut c_void)?;
            self.stream_on = true;
        }

        // Use poll() to wait for data with the configured timeout
        let mut pfd = pollfd {
            fd: self.fd.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        let poll_ret = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if poll_ret < 0 {
            return Err(anyhow::anyhow!("poll failed: {}", std::io::Error::last_os_error()));
        }
        if poll_ret == 0 {
            return Err(anyhow::anyhow!("Capture timed out after {}ms", timeout_ms));
        }

        let mut buf = v4l2_buffer {
            type_: V4L2_BUF_TYPE_VIDEO_CAPTURE,
            memory: V4L2_MEMORY_MMAP,
            ..unsafe { std::mem::zeroed() }
        };
        if ioctl(self.fd.as_raw_fd(), VIDIOC_DQBUF, &mut buf as *mut _ as *mut c_void).is_err() {
            let err = std::io::Error::last_os_error();
            return Err(anyhow::anyhow!("Failed to capture frame: {}", err));
        }

        let index = buf.index as usize;
        let Some(mapped) = self.buffers.get(index) else {
            return Err(anyhow::anyhow!(
                "driver dequeued buffer index {index}, only {} are mapped",
                self.buffers.len()
            ));
        };

        // `bytesused` comes from the driver and is not trusted to fit the
        // mapping: this is the one place external data sizes an unsafe read,
        // and an oversized value would run off the end of the mmap.
        let bytes_used = (buf.bytesused as usize).min(mapped.length);
        if bytes_used < buf.bytesused as usize {
            tracing::warn!(
                reported = buf.bytesused,
                mapped = mapped.length,
                "driver reported more bytes than the buffer holds; truncating"
            );
        }
        let data_slice = unsafe { std::slice::from_raw_parts(mapped.ptr as *const u8, bytes_used) };
        let converted = frame_from_bytes(
            self.format,
            self.width,
            self.height,
            self.bytes_per_line,
            data_slice,
        );

        // Hand the buffer straight back so the ring stays full.
        let _ = ioctl(self.fd.as_raw_fd(), VIDIOC_QBUF, &mut buf as *mut _ as *mut c_void);
        let data = converted?;

        Ok(IrFrame { data, width: self.width, height: self.height })
    }

    /// Capture a frame, preferring an illuminated one.
    ///
    /// Windows Hello IR modules commonly strobe their illuminator, emitting a
    /// lit frame and a near-black ambient frame alternately. On the reference
    /// ASUS sensor the lit frames average 48–96 (of 255) and the dark ones
    /// 2–8, strictly alternating at 15 fps.
    ///
    /// A dark frame is not merely useless: histogram equalisation stretches its
    /// 0–23 range across the full scale and turns sensor noise into a
    /// high-contrast grey field, which the detector then searches in vain.
    /// Worse, a capture interval that happens to be an even number of frames
    /// locks onto one phase, so an unlucky caller sees *only* dark frames.
    ///
    /// Taking the brighter of two consecutive frames sidesteps all of that
    /// without assuming the strobe exists: on a camera that does not strobe the
    /// two frames are alike and either will do.
    pub fn capture_illuminated_frame(&mut self, timeout_ms: i32) -> Result<IrFrame> {
        let first = self.capture_frame(timeout_ms)?;

        // If the second capture fails, the first is still a usable answer.
        let second = match self.capture_frame(timeout_ms) {
            Ok(f) => f,
            Err(e) => {
                tracing::debug!("second frame of pair failed, using the first: {e}");
                return Ok(first);
            }
        };

        let (a, b) = (first.mean_intensity(), second.mean_intensity());
        tracing::trace!(first_mean = a, second_mean = b, "illumination pair");
        Ok(if b > a { second } else { first })
    }

    fn stop_stream(&mut self) {
        if self.stream_on {
            let stream_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            let _ = ioctl(self.fd.as_raw_fd(), VIDIOC_STREAMOFF, &stream_type as *const _ as *mut c_void);
            self.stream_on = false;
        }
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        self.stop_stream();
        for b in &self.buffers {
            unsafe { munmap(b.ptr, b.length) };
        }
    }
}

pub fn capture_ir_frame(device_path: &str, timeout_ms: i32) -> Result<IrFrame> {
    let mut cam = Camera::open(device_path)?;
    let frame = cam.capture_illuminated_frame(timeout_ms)?;
    cam.stop_stream();
    Ok(frame)
}

fn ioctl(fd: i32, request: u64, arg: *mut c_void) -> Result<i32> {
    let ret = unsafe { libc::ioctl(fd, request as libc::Ioctl, arg) };
    if ret < 0 {
        Err(anyhow::anyhow!("ioctl failed: {}", std::io::Error::last_os_error()))
    } else {
        Ok(ret)
    }
}

/// Does this V4L2 device name look like an IR sensor?
///
/// Matched on word boundaries rather than as a substring: plain `contains("ir")`
/// also fires on "Virtual Camera" (v4l2loopback) and "BRIO", either of which
/// would be picked as the authentication camera ahead of the real IR sensor.
pub fn name_suggests_ir(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| word == "ir" || word == "infrared")
}

/// Enumerate IR capture devices, best candidate first.
///
/// UVC cameras commonly expose several `/dev/videoN` nodes under one name —
/// typically a capture node followed by a metadata node that accepts no
/// frames. Each candidate is opened to confirm it really is a GREY capture
/// device before being offered.
pub fn enumerate_ir_cameras() -> Vec<(String, String)> {
    let base = std::path::Path::new("/sys/class/video4linux");
    let mut candidates: Vec<(String, String)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(base) {
        for entry in entries.flatten() {
            let Ok(name) = std::fs::read_to_string(entry.path().join("name")) else {
                continue;
            };
            let name = name.trim().to_string();
            if !name_suggests_ir(&name) {
                continue;
            }
            let Some(device_name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            candidates.push((format!("/dev/{}", device_name), name));
        }
    }
    // Sort numerically: /dev/video9 must order before /dev/video10.
    candidates.sort_by_key(|(path, _)| {
        (
            path.trim_start_matches("/dev/video")
                .parse::<u32>()
                .unwrap_or(u32::MAX),
            path.clone(),
        )
    });
    candidates
        .into_iter()
        .filter(|(path, _)| Camera::open(path).is_ok())
        .collect()
}

pub fn detect_ir_camera() -> Option<String> {
    enumerate_ir_cameras()
        .into_iter()
        .next()
        .map(|(path, _)| path)
}

/// Is `path` a real IR capture device on this machine?
///
/// Lets an unprivileged setting name *which* IR sensor to use without letting
/// it name an arbitrary video source: the device must live under `/dev`, carry
/// an IR-looking name in sysfs, and open as a GREY capture node. Selecting
/// among the sensors physically present is a preference; pointing the
/// authentication camera at some other stream is not.
pub fn is_ir_capture_device(path: &str) -> bool {
    let Some(node) = path.strip_prefix("/dev/") else {
        return false;
    };
    if node.is_empty() || node.contains('/') || node.contains("..") {
        return false;
    }

    let name_path = std::path::Path::new("/sys/class/video4linux")
        .join(node)
        .join("name");
    let Ok(name) = std::fs::read_to_string(name_path) else {
        return false;
    };
    if !name_suggests_ir(name.trim()) {
        return false;
    }

    // Camera::open enforces the GREY pixel format and sane geometry.
    Camera::open(path).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_ir_camera_names() {
        assert!(name_suggests_ir("Integrated IR Camera"));
        assert!(name_suggests_ir("Chicony USB2.0 Camera: Infrared"));
        assert!(name_suggests_ir("ir-camera"));
        assert!(name_suggests_ir("IR"));
    }

    #[test]
    fn does_not_match_ir_inside_unrelated_words() {
        // These are the cases plain substring matching got wrong.
        assert!(!name_suggests_ir("Virtual Camera"));
        assert!(!name_suggests_ir("Logitech BRIO"));
        assert!(!name_suggests_ir("Integrated Webcam"));
        assert!(!name_suggests_ir("Mirror Cam"));
    }

    fn frame() -> IrFrame {
        IrFrame {
            data: vec![1, 2, 3, 4, 5, 6],
            width: 2,
            height: 3,
        }
    }

    #[test]
    fn rotates_clockwise_90() {
        let rotated = frame().rotated(FrameRotation::Clockwise90);
        assert_eq!((rotated.width, rotated.height), (3, 2));
        assert_eq!(rotated.data, vec![5, 3, 1, 6, 4, 2]);
    }

    #[test]
    fn rotates_180() {
        let rotated = frame().rotated(FrameRotation::Rotate180);
        assert_eq!((rotated.width, rotated.height), (2, 3));
        assert_eq!(rotated.data, vec![6, 5, 4, 3, 2, 1]);
    }

    #[test]
    fn rotates_clockwise_270() {
        let rotated = frame().rotated(FrameRotation::Clockwise270);
        assert_eq!((rotated.width, rotated.height), (3, 2));
        assert_eq!(rotated.data, vec![2, 4, 6, 1, 3, 5]);
    }

    #[test]
    fn grey_rows_respect_the_driver_stride() {
        let data = frame_from_bytes(PixelFormat::Grey, 2, 2, 4, &[1, 2, 9, 9, 3, 4, 9, 9]).unwrap();
        assert_eq!(data, vec![257, 514, 771, 1028]);
    }

    #[test]
    fn yuyv_uses_only_the_luma_bytes() {
        let data = frame_from_bytes(
            PixelFormat::Yuyv,
            2,
            2,
            8,
            &[10, 128, 20, 64, 0, 0, 0, 0, 30, 128, 40, 64, 0, 0, 0, 0],
        )
        .unwrap();
        assert_eq!(data, vec![10 * 257, 20 * 257, 30 * 257, 40 * 257]);
    }

    #[test]
    fn short_buffers_are_rejected() {
        assert!(frame_from_bytes(PixelFormat::Yuyv, 2, 1, 4, &[1, 2, 3]).is_err());
        assert!(frame_from_bytes(PixelFormat::Grey, 2, 1, 1, &[1, 2]).is_err());
    }
}
