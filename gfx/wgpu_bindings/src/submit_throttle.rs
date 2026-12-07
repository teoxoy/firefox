/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

//! How the GPU process paces `GPUQueue.submit()` calls.
//!
//! For each throttled queue, the GPU process shares a
//! [`QueueSubmitThrottleHeader`] with the content process, and a semaphore with
//! which it wakes the content process when the header changes. The content
//! process blocks in `submit()` until the header allows the submit it is about
//! to send. Submits are numbered from 1 in the order the content process sends
//! them.

use crate::server::WebGPUParentPtr;
use crate::{RemoteTextureId, RemoteTextureOwnerId};

use gecko_profiler::schema::{Format, Location};
use gecko_profiler::{
    gecko_profiler_category, JSONWriter, MarkerOptions, MarkerSchema, MarkerThreadId, MarkerTiming,
    ProfilerMarker, ProfilerTime,
};
use serde::{Deserialize, Serialize};
use wgpu_core_remote_types::id;

use std::collections::HashMap;
use std::ffi::c_char;
use std::fmt::{self, Write as _};
use std::num::NonZeroU32;
use std::os::raw::c_void;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What keeps the content process from sending another submit on a queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueSubmitThrottleReason {
    SubmitsInFlight,
    FramesInFlight,
}

impl fmt::Display for QueueSubmitThrottleReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            QueueSubmitThrottleReason::SubmitsInFlight => "submits in flight limit",
            QueueSubmitThrottleReason::FramesInFlight => "frames in flight limit",
        })
    }
}

/// Content may write anything here, so the GPU process only ever reads
/// `waiting_for_seq`, to decide whether to signal.
pub struct QueueSubmitThrottleHeader {
    /// Written by the GPU process: the last submit the content process may send.
    allowed_seq: AtomicU64,
    /// Written by the content process: the submit it is blocked on, or 0.
    waiting_for_seq: AtomicU64,
    /// Written by the GPU process before it allows any submit: its in-flight
    /// submit limit, or 0, so that both processes name submit rows alike.
    max_in_flight_submits: AtomicU64,
    /// Written by the GPU process for the content process's profiler markers:
    /// how many submits it has received, and how many of those are done.
    received: AtomicU64,
    finished: AtomicU64,
}

#[no_mangle]
pub extern "C" fn wgpu_queue_submit_throttle_header_size() -> usize {
    std::mem::size_of::<QueueSubmitThrottleHeader>()
}

/// The header in the `len` bytes of shared memory at `data`, as received by
/// the content process, or null if they can't hold one.
#[no_mangle]
pub extern "C" fn wgpu_client_queue_submit_throttle_header(
    data: *const c_void,
    len: usize,
) -> *const QueueSubmitThrottleHeader {
    let header = data.cast::<QueueSubmitThrottleHeader>();
    if header.is_null()
        || !header.is_aligned()
        || len < std::mem::size_of::<QueueSubmitThrottleHeader>()
    {
        return std::ptr::null();
    }
    header
}

/// How `wgpu_client_queue_submit_wait` reaches the queue's semaphore and IPC
/// channel, which C++ owns.
#[repr(C)]
pub struct QueueSubmitWaitCallbacks {
    /// Waits up to `timeout_ms` for the semaphore. Returns false on a timeout
    /// or an error.
    pub wait: unsafe extern "C" fn(user_data: *mut c_void, timeout_ms: u32) -> bool,
    /// Whether the GPU process is still reachable: a dead one never signals.
    pub can_send: unsafe extern "C" fn(user_data: *mut c_void) -> bool,
    pub user_data: *mut c_void,
}

const WAIT_SLICE_MS: u32 = 100;

/// What `wgpu_client_queue_submit_wait` saw, for the profiler.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueueSubmitWait {
    pub throttled: bool,
    /// When the submit reached the throttle: earlier submits that the GPU
    /// process hadn't received yet.
    pub in_delivery: u64,
    /// When the submit reached the throttle: submits that the GPU process had
    /// received but not finished.
    pub in_flight: u64,
}

/// Blocks until the GPU process allows the content process to send submit
/// `seq`, or until it is unreachable.
#[no_mangle]
pub unsafe extern "C" fn wgpu_client_queue_submit_wait(
    header: &QueueSubmitThrottleHeader,
    seq: u64,
    callbacks: QueueSubmitWaitCallbacks,
) -> QueueSubmitWait {
    let received = header.received.load(SeqCst);
    let finished = header.finished.load(SeqCst);
    let mut wait = QueueSubmitWait {
        throttled: false,
        in_delivery: seq.saturating_sub(1).saturating_sub(received),
        in_flight: received.saturating_sub(finished),
    };
    let allowed = || seq <= header.allowed_seq.load(SeqCst);
    if allowed() {
        return wait;
    }
    // Publish what we wait for before re-checking, so that the GPU process
    // either sees it and signals, or raised the allowance before the re-check.
    header.waiting_for_seq.store(seq, SeqCst);
    while !allowed() && unsafe { (callbacks.can_send)(callbacks.user_data) } {
        let slice_start = Instant::now();
        if !unsafe { (callbacks.wait)(callbacks.user_data, WAIT_SLICE_MS) } {
            // A broken semaphore fails at once; sleep out the slice instead of
            // spinning.
            let slice = Duration::from_millis(WAIT_SLICE_MS.into());
            std::thread::sleep(slice.saturating_sub(slice_start.elapsed()));
        }
    }
    header.waiting_for_seq.store(0, SeqCst);
    // A wait that ended because the GPU process is gone wasn't throttling.
    wait.throttled = allowed();
    wait
}

/// Profiles a `GPUQueue.submit()` call on `queue_id` that started at `start`
/// (see `wgpu_raw_profiler_time`) and has sent its submit. `header` is null and
/// `seq` is 0 if the queue isn't throttled.
#[no_mangle]
pub extern "C" fn wgpu_client_profile_queue_submit(
    header: Option<&QueueSubmitThrottleHeader>,
    queue_id: id::QueueId,
    seq: u64,
    wait: QueueSubmitWait,
    start: u64,
) {
    if start == 0 || !gecko_profiler::current_thread_is_being_profiled_for_markers() {
        return;
    }
    let mut text = String::new();
    if seq != 0 {
        let _ = write!(
            text,
            "submit #{seq}, {} in delivery, {} in flight",
            wait.in_delivery, wait.in_flight
        );
    }
    let throttled = wait.throttled;
    if throttled {
        text.push_str(", throttled");
    }
    let max_in_flight = header.map_or(0, |header| header.max_in_flight_submits.load(SeqCst));
    gecko_profiler::add_marker(
        &submit_profiler_name(queue_id, seq, max_in_flight, Phase::Content),
        gecko_profiler_category!(Graphics, WebGPU),
        MarkerOptions {
            timing: MarkerTiming::interval_until_now_from(ProfilerTime::from_raw(start)),
            ..Default::default()
        },
        QueueSubmitMarker { text, throttled },
    );
}

/// Shown in yellow when the submit was throttled.
#[derive(Serialize, Deserialize, Debug)]
struct QueueSubmitMarker {
    text: String,
    throttled: bool,
}

impl ProfilerMarker for QueueSubmitMarker {
    fn marker_type_name() -> &'static str {
        "WebGPUQueueSubmit"
    }

    fn marker_type_display() -> MarkerSchema {
        // Labeled like text markers, which the other WebGPU rows use, so the
        // tooltip is titled with the row name.
        let mut schema = MarkerSchema::new(&[Location::MarkerChart, Location::MarkerTable]);
        schema.set_chart_label("{marker.data.text}");
        schema.set_table_label("{marker.name} - {marker.data.text}");
        schema.add_key_label_format("text", "Details", Format::String);
        schema.set_color_field("color");
        schema
    }

    fn stream_json_marker_data(&self, json_writer: &mut JSONWriter) {
        json_writer.string_property("text", &self.text);
        if self.throttled {
            json_writer.string_property("color", "yellow");
        }
    }
}

/// The WebGPU profiler rows, in the order the marker chart shows them. C++
/// records some of them, with names from `wgpu_profiler_row_name`.
#[repr(C)]
#[derive(Clone, Copy)]
pub enum ProfilerRow {
    SendMessages,
    RecvMessages,
    /// Followed by the queue, the in-flight slot and a `Phase`.
    Submit,
    SubmitsInFlight,
    /// Followed by the canvas and a `Phase`.
    Present,
    FramesInFlight,
    SubmitLimitReached,
}

impl ProfilerRow {
    /// NUL-terminated for C++. The marker chart sorts rows by name, and
    /// circled digits sort after letters and in order.
    fn name_with_nul(self) -> &'static str {
        match self {
            ProfilerRow::SendMessages => "WebGPU: ① SendMessages\0",
            ProfilerRow::RecvMessages => "WebGPU: ② RecvMessages\0",
            ProfilerRow::Submit => "WebGPU: ③ Submit\0",
            ProfilerRow::SubmitsInFlight => "WebGPU: ④ Submits in flight\0",
            ProfilerRow::Present => "WebGPU: ⑤ Present\0",
            ProfilerRow::FramesInFlight => "WebGPU: ⑥ Frames in flight\0",
            ProfilerRow::SubmitLimitReached => "WebGPU: ⑦ Submit limit reached\0",
        }
    }
}

impl fmt::Display for ProfilerRow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name_with_nul().trim_end_matches('\0'))
    }
}

#[no_mangle]
pub extern "C" fn wgpu_profiler_row_name(row: ProfilerRow) -> *const c_char {
    row.name_with_nul().as_ptr().cast()
}

/// Which part of a submit or present a row shows.
#[derive(Clone, Copy)]
enum Phase {
    /// The content process's part: the whole `GPUQueue.submit()` call,
    /// including any throttling, or sending a present.
    Content,
    /// From the content process sending it until the GPU process starts it.
    Delivery,
    /// From the GPU process starting it until the GPU finishes a submit, or
    /// until a present's frame is ready for the compositor: once the GPU has
    /// finished the frame's last submit for a shared texture, or once the
    /// pixels are read back otherwise.
    Execution,
}

/// Sorts in phase order, so each submit's or present's rows are adjacent and in
/// order.
impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Phase::Content => "content",
            Phase::Delivery => "delivery",
            Phase::Execution => "execution",
        })
    }
}

/// A queue as named in profiler markers.
struct QueueLabel(id::QueueId);

impl fmt::Display for QueueLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (index, epoch) = self.0.unzip();
        write!(f, "queue {index},{epoch}")
    }
}

fn queue_profiler_name(row: ProfilerRow, queue_id: id::QueueId) -> String {
    format!("{row} ({})", QueueLabel(queue_id))
}

/// The `ProfilerRow::Submit` row of submit `seq`, or 0 if it has no number, on
/// `queue_id`, whose in-flight submit limit is `max_in_flight`, or 0 if none.
fn submit_profiler_name(
    queue_id: id::QueueId,
    seq: u64,
    max_in_flight: u64,
    phase: Phase,
) -> String {
    let mut name = queue_profiler_name(ProfilerRow::Submit, queue_id);
    // One row per in-flight slot, so the rows step down in submit order instead
    // of being packed. Zero-padded since rows sort by name.
    if seq != 0 && max_in_flight > 1 {
        let width = (max_in_flight - 1).to_string().len();
        let _ = write!(name, " #{:0width$}", seq % max_in_flight);
    }
    let _ = write!(name, " {phase}");
    name
}

fn canvas_profiler_name(row: ProfilerRow, canvas_id: RemoteTextureOwnerId) -> String {
    format!("{row} (canvas {})", canvas_id.0)
}

fn add_interval_marker(name: &str, timing: MarkerTiming, thread_id: MarkerThreadId, text: &str) {
    gecko_profiler::add_text_marker(
        name,
        gecko_profiler_category!(Graphics, WebGPU),
        MarkerOptions {
            timing,
            thread_id,
            ..Default::default()
        },
        text,
    );
}

/// A raw profiler time, or 0 if the profiler isn't running. The content process
/// attaches one to messages for `add_delivery_marker`.
#[no_mangle]
pub extern "C" fn wgpu_raw_profiler_time() -> u64 {
    if gecko_profiler::is_active() {
        ProfilerTime::now().to_raw()
    } else {
        0
    }
}

/// Profiles the time from when the content process sent a message, given by its
/// `wgpu_raw_profiler_time`, until `end`.
fn add_delivery_marker(
    name: &str,
    sent_at: u64,
    end: ProfilerTime,
    thread: MarkerThreadId,
    text: &str,
) {
    // Content controls `sent_at`, so skip times after `end`.
    if sent_at == 0
        || sent_at > end.to_raw()
        || !gecko_profiler::thread_is_being_profiled_for_markers(thread)
    {
        return;
    }
    add_interval_marker(
        name,
        MarkerTiming::interval(ProfilerTime::from_raw(sent_at), end),
        thread,
        text,
    );
}

/// Records a present's delivery and execution rows when dropped, since only C++
/// knows the queue. C++ owns it, from `wgpu_server_present_profiler_guard_new`
/// until the present's frame is ready or the present fails, and then drops it
/// with `wgpu_server_present_profiler_guard_drop`, or hands it to
/// `wgpu_server_queue_submit_pacer_present` to drop once the frame's GPU work
/// is done.
pub struct PresentProfilerGuard {
    canvas_id: RemoteTextureOwnerId,
    remote_texture_id: u64,
    /// See `wgpu_raw_profiler_time`.
    sent_at: u64,
    /// `None` if the present failed before finding its swap chain.
    queue_id: Option<id::QueueId>,
    start: ProfilerTime,
    thread: MarkerThreadId,
}

/// Starts profiling a present of `remote_texture_id` on `canvas_id`, which the
/// content process sent at `sent_at` (see `wgpu_raw_profiler_time`). Returns
/// null if this thread isn't being profiled.
#[no_mangle]
pub extern "C" fn wgpu_server_present_profiler_guard_new(
    canvas_id: RemoteTextureOwnerId,
    remote_texture_id: RemoteTextureId,
    sent_at: u64,
) -> Option<Box<PresentProfilerGuard>> {
    let thread = MarkerThreadId::current_thread();
    if !gecko_profiler::thread_is_being_profiled_for_markers(thread) {
        return None;
    }
    Some(Box::new(PresentProfilerGuard {
        canvas_id,
        remote_texture_id: remote_texture_id.0,
        sent_at,
        queue_id: None,
        start: ProfilerTime::now(),
        thread,
    }))
}

fn present_profiler_name(canvas_id: RemoteTextureOwnerId, phase: Phase) -> String {
    format!(
        "{} {phase}",
        canvas_profiler_name(ProfilerRow::Present, canvas_id)
    )
}

/// `queue_id` is `None` if the GPU process didn't find the present's swap chain.
fn present_profiler_text(remote_texture_id: u64, queue_id: Option<id::QueueId>) -> String {
    let mut text = format!("remote texture {remote_texture_id}");
    if let Some(queue_id) = queue_id {
        let _ = write!(text, ", {}", QueueLabel(queue_id));
    }
    text
}

/// Profiles the content process's part of a present of `remote_texture_id` on
/// `canvas_id`, which started at `start` (see `wgpu_raw_profiler_time`) and has
/// just been sent.
#[no_mangle]
pub extern "C" fn wgpu_client_profile_present(
    canvas_id: RemoteTextureOwnerId,
    remote_texture_id: RemoteTextureId,
    queue_id: id::QueueId,
    start: u64,
) {
    if start == 0 || !gecko_profiler::current_thread_is_being_profiled_for_markers() {
        return;
    }
    add_interval_marker(
        &present_profiler_name(canvas_id, Phase::Content),
        MarkerTiming::interval_until_now_from(ProfilerTime::from_raw(start)),
        MarkerThreadId::default(),
        &present_profiler_text(remote_texture_id.0, Some(queue_id)),
    );
}

impl Drop for PresentProfilerGuard {
    fn drop(&mut self) {
        let text = present_profiler_text(self.remote_texture_id, self.queue_id);
        add_delivery_marker(
            &present_profiler_name(self.canvas_id, Phase::Delivery),
            self.sent_at,
            self.start.clone(),
            self.thread,
            &text,
        );
        add_interval_marker(
            &present_profiler_name(self.canvas_id, Phase::Execution),
            MarkerTiming::interval_until_now_from(self.start.clone()),
            self.thread,
            &text,
        );
    }
}

#[no_mangle]
pub extern "C" fn wgpu_server_present_profiler_guard_set_queue(
    guard: &mut PresentProfilerGuard,
    queue_id: id::QueueId,
) {
    guard.queue_id = Some(queue_id);
}

#[no_mangle]
pub extern "C" fn wgpu_server_present_profiler_guard_drop(
    guard: Option<Box<PresentProfilerGuard>>,
) {
    drop(guard);
}

/// Profiles a count over time as back-to-back interval markers on one row, each
/// showing the count it held. Zero shows as a gap.
struct CountMarkers {
    name: String,
    unit: &'static str,
    thread: MarkerThreadId,
    count: u64,
    since: ProfilerTime,
}

impl CountMarkers {
    fn new(name: String, unit: &'static str, thread: MarkerThreadId) -> CountMarkers {
        CountMarkers {
            name,
            unit,
            thread,
            count: 0,
            since: ProfilerTime::now(),
        }
    }

    fn set(&mut self, count: u64) {
        if count == self.count {
            return;
        }
        // One reading ends this interval and starts the next, so they abut
        // instead of overlapping, which would split them across rows.
        let now = ProfilerTime::now();
        let start = std::mem::replace(&mut self.since, now.clone());
        let old_count = std::mem::replace(&mut self.count, count);
        if old_count != 0 && gecko_profiler::thread_is_being_profiled_for_markers(self.thread) {
            add_interval_marker(
                &self.name,
                MarkerTiming::interval(start, now),
                self.thread,
                &format!("{old_count} {}", self.unit),
            );
        }
    }
}

impl Drop for CountMarkers {
    fn drop(&mut self) {
        self.set(0);
    }
}

extern "C" {
    /// Creates the shared memory and semaphore of `queue_id`'s throttle and
    /// sends them to the content process. Returns null on failure.
    fn wgpu_parent_create_queue_submit_throttle(
        parent: WebGPUParentPtr,
        queue_id: id::QueueId,
    ) -> *mut c_void;
    fn wgpu_parent_queue_submit_throttle_header(throttle: *mut c_void) -> *const c_void;
    /// Wakes the content process. May be called on any thread.
    fn wgpu_parent_queue_submit_throttle_signal(throttle: *mut c_void);
    fn wgpu_parent_queue_submit_throttle_delete(throttle: *mut c_void);
}

/// The GPU-process end of a throttle's shared memory and semaphore, which C++
/// owns.
struct QueueSubmitThrottleIpc {
    object: *mut c_void,
    /// Valid until `object` is deleted.
    header: *const QueueSubmitThrottleHeader,
}

// SAFETY: C++ allows signaling and deleting on any thread, and the header is
// only accessed through atomics.
unsafe impl Send for QueueSubmitThrottleIpc {}
unsafe impl Sync for QueueSubmitThrottleIpc {}

impl QueueSubmitThrottleIpc {
    fn header(&self) -> &QueueSubmitThrottleHeader {
        unsafe { &*self.header }
    }

    fn signal(&self) {
        unsafe { wgpu_parent_queue_submit_throttle_signal(self.object) }
    }
}

impl Drop for QueueSubmitThrottleIpc {
    fn drop(&mut self) {
        unsafe { wgpu_parent_queue_submit_throttle_delete(self.object) }
    }
}

struct Canvas {
    /// The last submit that rendered to the canvas since it last presented.
    last_submit: u64,
    frames_in_flight: u32,
    frames_in_flight_markers: CountMarkers,
}

impl Canvas {
    fn new(canvas_id: RemoteTextureOwnerId, thread: MarkerThreadId) -> Canvas {
        Canvas {
            last_submit: 0,
            frames_in_flight: 0,
            frames_in_flight_markers: CountMarkers::new(
                canvas_profiler_name(ProfilerRow::FramesInFlight, canvas_id),
                "frames in flight",
                thread,
            ),
        }
    }
}

/// A canvas's presented frame, which a running submit ends.
struct FrameEnd {
    canvas_id: RemoteTextureOwnerId,
    /// Ends the present's execution row, for presents of shared textures.
    present_guard: Option<Box<PresentProfilerGuard>>,
}

/// Why and since when the content process can't send another submit.
struct Throttle {
    reason: QueueSubmitThrottleReason,
    limit: Option<NonZeroU32>,
    /// For `QueueSubmitThrottleReason::FramesInFlight`, one of the canvases at
    /// the limit.
    canvas: Option<RemoteTextureOwnerId>,
    start: ProfilerTime,
}

/// The throttle as shown in the GPU process's profiler markers.
impl fmt::Display for Throttle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.reason)?;
        if let Some(limit) = self.limit {
            write!(f, " ({limit})")?;
        }
        if let Some(canvas) = self.canvas {
            write!(f, " on canvas {}", canvas.0)?;
        }
        Ok(())
    }
}

struct QueueSubmitPacerState {
    max_frames_in_flight_per_canvas: Option<NonZeroU32>,
    received: u64,
    finished: u64,
    /// Keyed by submit number; only running submits that rendered to a
    /// canvas, with the presented frames they end.
    running_canvas_submits: HashMap<u64, Vec<FrameEnd>>,
    canvases: HashMap<RemoteTextureOwnerId, Canvas>,
    canvases_at_frame_limit: u32,
    /// `None` while the content process may send another submit.
    throttle: Option<Throttle>,
    submits_in_flight_markers: CountMarkers,
}

impl QueueSubmitPacerState {
    fn is_at_frame_limit(&self, frames: u32) -> bool {
        self.max_frames_in_flight_per_canvas
            .is_some_and(|max| frames >= max.get())
    }

    fn set_frames_in_flight(&mut self, canvas_id: RemoteTextureOwnerId, frames: u32) {
        let Some(canvas) = self.canvases.get_mut(&canvas_id) else {
            return;
        };
        let old_frames = std::mem::replace(&mut canvas.frames_in_flight, frames);
        canvas.frames_in_flight_markers.set(frames.into());
        match (
            self.is_at_frame_limit(old_frames),
            self.is_at_frame_limit(frames),
        ) {
            (false, true) => self.canvases_at_frame_limit += 1,
            (true, false) => self.canvases_at_frame_limit -= 1,
            _ => {}
        }
    }

    fn canvas_at_frame_limit(&self) -> Option<RemoteTextureOwnerId> {
        self.canvases
            .iter()
            .find(|(_, canvas)| self.is_at_frame_limit(canvas.frames_in_flight))
            .map(|(&id, _)| id)
    }
}

/// Keeps state only for submits still running on the GPU and canvases with a
/// live swap chain, so a hostile content process can't grow it.
pub(crate) struct QueueSubmitPacer {
    queue_id: id::QueueId,
    /// The thread markers are attributed to, since some are recorded elsewhere.
    thread: MarkerThreadId,
    ipc: QueueSubmitThrottleIpc,
    max_in_flight_submits: Option<NonZeroU32>,
    state: Mutex<QueueSubmitPacerState>,
}

impl QueueSubmitPacer {
    /// Sets up `queue_id`'s throttle. Returns `None`, after which the queue is
    /// simply unthrottled, if both limits are off or the setup fails.
    pub(crate) fn new(parent: WebGPUParentPtr, queue_id: id::QueueId) -> Option<QueueSubmitPacer> {
        let max_in_flight_submits = NonZeroU32::new(static_prefs::pref!(
            "dom.webgpu.max-in-flight-submits-per-queue"
        ));
        let max_frames_in_flight_per_canvas = NonZeroU32::new(static_prefs::pref!(
            "dom.webgpu.max-frames-in-flight-per-canvas"
        ));
        if max_in_flight_submits.is_none() && max_frames_in_flight_per_canvas.is_none() {
            return None;
        }
        let object = unsafe { wgpu_parent_create_queue_submit_throttle(parent, queue_id) };
        if object.is_null() {
            return None;
        }
        let ipc = QueueSubmitThrottleIpc {
            object,
            header: unsafe { wgpu_parent_queue_submit_throttle_header(object) }.cast(),
        };
        ipc.header().max_in_flight_submits.store(
            max_in_flight_submits.map_or(0, |max| max.get().into()),
            SeqCst,
        );
        let thread = MarkerThreadId::current_thread();
        let pacer = QueueSubmitPacer {
            queue_id,
            thread,
            ipc,
            max_in_flight_submits,
            state: Mutex::new(QueueSubmitPacerState {
                max_frames_in_flight_per_canvas,
                received: 0,
                finished: 0,
                running_canvas_submits: HashMap::new(),
                canvases: HashMap::new(),
                canvases_at_frame_limit: 0,
                throttle: None,
                submits_in_flight_markers: CountMarkers::new(
                    queue_profiler_name(ProfilerRow::SubmitsInFlight, queue_id),
                    "submits in flight",
                    thread,
                ),
            }),
        };
        pacer.update_allowance(&mut pacer.state.lock().unwrap());
        Some(pacer)
    }

    fn on_submit_received(&self, canvases: &[RemoteTextureOwnerId]) -> u64 {
        let mut state = self.state.lock().unwrap();
        state.received += 1;
        let in_flight = state.received - state.finished;
        state.submits_in_flight_markers.set(in_flight);
        let seq = state.received;
        if !canvases.is_empty() {
            state.running_canvas_submits.insert(seq, Vec::new());
            for &canvas_id in canvases {
                state
                    .canvases
                    .entry(canvas_id)
                    .or_insert_with(|| Canvas::new(canvas_id, self.thread))
                    .last_submit = seq;
            }
        }
        self.update_allowance(&mut state);
        seq
    }

    /// The canvas's frame is done once its last submit is, and then
    /// `present_guard` is dropped. If that submit is already done, or there is
    /// none, it is dropped now.
    pub(crate) fn on_present(
        &self,
        canvas_id: RemoteTextureOwnerId,
        present_guard: Option<Box<PresentProfilerGuard>>,
    ) {
        let mut state = self.state.lock().unwrap();
        let state = &mut *state;
        let Some(canvas) = state.canvases.get_mut(&canvas_id) else {
            return;
        };
        let last_submit = std::mem::take(&mut canvas.last_submit);
        let frames = canvas.frames_in_flight + 1;
        let Some(frame_ends) = state.running_canvas_submits.get_mut(&last_submit) else {
            return;
        };
        // Checking for the canvas keeps each list within the number of
        // canvases.
        if frame_ends
            .iter()
            .any(|frame_end| frame_end.canvas_id == canvas_id)
        {
            return;
        }
        frame_ends.push(FrameEnd {
            canvas_id,
            present_guard,
        });
        state.set_frames_in_flight(canvas_id, frames);
        self.update_allowance(state);
    }

    pub(crate) fn on_canvas_dropped(&self, canvas_id: RemoteTextureOwnerId) {
        let mut state = self.state.lock().unwrap();
        state.set_frames_in_flight(canvas_id, 0);
        if state.canvases.remove(&canvas_id).is_some() {
            self.update_allowance(&mut state);
        }
    }

    /// May be called on any thread, once per submit, in any order.
    fn on_submit_done(&self, seq: u64) {
        let mut state = self.state.lock().unwrap();
        state.finished += 1;
        let in_flight = state.received - state.finished;
        state.submits_in_flight_markers.set(in_flight);
        for FrameEnd {
            canvas_id,
            present_guard,
        } in state
            .running_canvas_submits
            .remove(&seq)
            .unwrap_or_default()
        {
            drop(present_guard);
            // An id reused after a drop may find a canvas without these frames.
            if let Some(frames) = state
                .canvases
                .get(&canvas_id)
                .and_then(|canvas| canvas.frames_in_flight.checked_sub(1))
            {
                state.set_frames_in_flight(canvas_id, frames);
            }
        }
        self.update_allowance(&mut state);
    }

    fn update_allowance(&self, state: &mut QueueSubmitPacerState) {
        let header = self.ipc.header();
        let in_flight_allowed = self
            .max_in_flight_submits
            .map_or(u64::MAX, |max| state.finished + u64::from(max.get()));
        let mut allowed = in_flight_allowed;
        if state.canvases_at_frame_limit != 0 {
            // Allow nothing the content process hasn't already sent.
            allowed = allowed.min(state.received);
        }

        if state.received >= in_flight_allowed {
            self.set_throttle_reason(state, QueueSubmitThrottleReason::SubmitsInFlight);
        } else if state.received >= allowed {
            self.set_throttle_reason(state, QueueSubmitThrottleReason::FramesInFlight);
        } else {
            self.end_throttle(state);
        }
        header.received.store(state.received, SeqCst);
        header.finished.store(state.finished, SeqCst);
        header.allowed_seq.store(allowed, SeqCst);

        let waiting = header.waiting_for_seq.load(SeqCst);
        if waiting != 0
            && waiting <= allowed
            && header
                .waiting_for_seq
                .compare_exchange(waiting, 0, SeqCst, SeqCst)
                .is_ok()
        {
            self.ipc.signal();
        }
    }

    fn set_throttle_reason(
        &self,
        state: &mut QueueSubmitPacerState,
        reason: QueueSubmitThrottleReason,
    ) {
        if state
            .throttle
            .as_ref()
            .is_some_and(|throttle| throttle.reason == reason)
        {
            return;
        }
        self.end_throttle(state);
        let (limit, canvas) = match reason {
            QueueSubmitThrottleReason::SubmitsInFlight => (self.max_in_flight_submits, None),
            QueueSubmitThrottleReason::FramesInFlight => (
                state.max_frames_in_flight_per_canvas,
                state.canvas_at_frame_limit(),
            ),
        };
        state.throttle = Some(Throttle {
            reason,
            limit,
            canvas,
            start: ProfilerTime::now(),
        });
    }

    fn end_throttle(&self, state: &mut QueueSubmitPacerState) {
        let Some(throttle) = state.throttle.take() else {
            return;
        };
        if !gecko_profiler::thread_is_being_profiled_for_markers(self.thread) {
            return;
        }
        let text = throttle.to_string();
        add_interval_marker(
            &queue_profiler_name(ProfilerRow::SubmitLimitReached, self.queue_id),
            MarkerTiming::interval_until_now_from(throttle.start),
            self.thread,
            &text,
        );
    }
}

/// Reports from `Drop` so that submits that never reach the GPU, and poll tasks
/// dropped without running, also end.
pub(crate) struct QueueSubmitGuard {
    queue_id: id::QueueId,
    /// The queue's pacer, and this submit's number in it.
    paced: Option<(Arc<QueueSubmitPacer>, u64)>,
    start: ProfilerTime,
    /// The submitting thread, since the guard is usually dropped on another one.
    thread: MarkerThreadId,
    /// `None` until the submission reaches the GPU.
    submission_index: Option<wgc::SubmissionIndex>,
}

impl QueueSubmitGuard {
    /// Starts a submit that renders to `canvases`, which the content process
    /// sent at `sent_at` (see `wgpu_raw_profiler_time`). Call this in the order the
    /// content process sent the submits.
    pub(crate) fn new(
        queue_id: id::QueueId,
        pacer: Option<Arc<QueueSubmitPacer>>,
        canvases: &[RemoteTextureOwnerId],
        sent_at: u64,
    ) -> Self {
        let paced = pacer.map(|pacer| {
            let seq = pacer.on_submit_received(canvases);
            (pacer, seq)
        });
        let guard = QueueSubmitGuard {
            queue_id,
            paced,
            start: ProfilerTime::now(),
            thread: MarkerThreadId::current_thread(),
            submission_index: None,
        };
        // `sent_at` is 0 unless profiling, so this skips the formatting.
        if sent_at != 0 {
            let text = match &guard.paced {
                Some((_, seq)) => format!("submit #{seq}"),
                None => String::new(),
            };
            add_delivery_marker(
                &guard.profiler_name(Phase::Delivery),
                sent_at,
                guard.start.clone(),
                guard.thread,
                &text,
            );
        }
        guard
    }

    pub(crate) fn submitted(&mut self, submission_index: wgc::SubmissionIndex) {
        self.submission_index = Some(submission_index);
    }

    fn profiler_name(&self, phase: Phase) -> String {
        let (seq, max_in_flight) = match &self.paced {
            Some((pacer, seq)) => (
                *seq,
                pacer
                    .max_in_flight_submits
                    .map_or(0, |max| max.get().into()),
            ),
            None => (0, 0),
        };
        submit_profiler_name(self.queue_id, seq, max_in_flight, phase)
    }
}

impl Drop for QueueSubmitGuard {
    fn drop(&mut self) {
        if let Some((pacer, seq)) = &self.paced {
            pacer.on_submit_done(*seq);
        }
        if !gecko_profiler::thread_is_being_profiled_for_markers(self.thread) {
            return;
        }
        let mut text = match &self.paced {
            Some((_, seq)) => format!("submit #{seq}, "),
            None => String::new(),
        };
        match self.submission_index {
            Some(index) => {
                let _ = write!(text, "wgpu submission {index}");
            }
            None => text.push_str("failed"),
        }
        add_interval_marker(
            &self.profiler_name(Phase::Execution),
            MarkerTiming::interval_until_now_from(self.start.clone()),
            self.thread,
            &text,
        );
    }
}
