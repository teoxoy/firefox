/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at http://mozilla.org/MPL/2.0/. */

//! How the GPU process paces `GPUQueue.submit()` calls and canvas frames.
//!
//! Each `PWebGPU` actor pair shares one [`ThrottleTable`], and a semaphore
//! with which the GPU process wakes the content process when the table
//! changes. One content thread uses an actor, so it waits for one thing at a
//! time. Each paced queue and canvas has a [`Pacer`], which owns an entry of
//! the table that the content process chose. The content process blocks in
//! `submit()`, or in the `getCurrentTexture()` that starts a frame, until the
//! entry allows the submit or frame. Submits and frames are numbered from 1 in
//! the order the content process sends them, wrapping at `u32::MAX`; a frame
//! is sent when it is presented.

use crate::server::{Global, WebGPUParentPtr};
use crate::{RemoteTextureId, RemoteTextureOwnerId};

use gecko_profiler::schema::{Format, Location};
use gecko_profiler::{
    gecko_profiler_category, JSONWriter, MarkerOptions, MarkerSchema, MarkerThreadId, MarkerTiming,
    ProfilerMarker, ProfilerTime,
};
use nsstring::nsACString;
use serde::{Deserialize, Serialize};
use wgpu_core_remote_types::id;

use std::collections::HashMap;

use std::fmt::{self, Write as _};
use std::num::NonZeroU32;
use std::os::raw::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What a throttle paces. Each kind has its own in-flight limit.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub enum ThrottleKind {
    Submits,
    Frames,
}

/// A paced queue or canvas, as the content process names it in
/// `Message::SetThrottle`.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) enum ThrottleTarget {
    Submits(id::QueueId),
    Frames(RemoteTextureOwnerId),
}

impl ThrottleTarget {
    fn kind(self) -> ThrottleKind {
        match self {
            ThrottleTarget::Submits(_) => ThrottleKind::Submits,
            ThrottleTarget::Frames(_) => ThrottleKind::Frames,
        }
    }
}

/// Fills 64 KiB.
const THROTTLE_TABLE_CAPACITY: usize = 8190;

/// Shared by an actor's throttles. Content may write anything here, so the GPU
/// process only ever reads `waiting`, to decide whether to signal.
pub struct ThrottleTable {
    /// Written by the content process: the entry and seq it is blocked on, see
    /// `waiting_word`, or 0.
    waiting: AtomicU64,
    /// Written by the GPU process before sharing the table: each
    /// `ThrottleKind`'s in-flight limit, or 0 if it isn't paced.
    max_in_flight: [AtomicU32; 2],
    entries: [ThrottleEntry; THROTTLE_TABLE_CAPACITY],
}

const _: () = assert!(std::mem::size_of::<ThrottleTable>() == 64 * 1024);

/// Written by the GPU process: how many submits or frames it has received,
/// and how many of those are done. The content process may send up to
/// `finished + max_in_flight`.
pub struct ThrottleEntry {
    received: AtomicU32,
    finished: AtomicU32,
}

const WAITING: u64 = 1 << 63;

fn waiting_word(entry: u32, seq: u32) -> u64 {
    WAITING | (u64::from(entry) << 32) | u64::from(seq)
}

/// Whether `seq` is within `allowed`, the last seq allowed. Seqs wrap, but
/// the ones compared are never more than an in-flight limit apart.
fn is_allowed(allowed: u32, seq: u32) -> bool {
    allowed.wrapping_sub(seq) as i32 >= 0
}

#[no_mangle]
pub extern "C" fn wgpu_throttle_table_size() -> usize {
    std::mem::size_of::<ThrottleTable>()
}

/// The table in the `len` bytes of shared memory at `data`, as received by
/// the content process, or null if they can't hold one.
#[no_mangle]
pub extern "C" fn wgpu_client_throttle_table(
    data: *const c_void,
    len: usize,
) -> *const ThrottleTable {
    let table = data.cast::<ThrottleTable>();
    if table.is_null() || !table.is_aligned() || len < std::mem::size_of::<ThrottleTable>() {
        return std::ptr::null();
    }
    table
}

/// Prepares `entry` of `table` for a new throttle of `kind`, before the
/// content process sends it in `Message::SetThrottle`. Returns false if `kind`
/// isn't paced or `entry` is out of range.
#[no_mangle]
pub extern "C" fn wgpu_client_throttle_entry_claim(
    table: &ThrottleTable,
    kind: ThrottleKind,
    entry: u32,
) -> bool {
    let Some(shared) = table.entries.get(entry as usize) else {
        return false;
    };
    if table.max_in_flight[kind as usize].load(SeqCst) == 0 {
        return false;
    }
    // Until the GPU process claims the entry too, its previous throttle may
    // still write it; the wait then flushes, so the claim arrives and resets it.
    shared.received.store(0, SeqCst);
    shared.finished.store(0, SeqCst);
    true
}

/// How `wgpu_client_throttle_wait` reaches the table's semaphore and IPC
/// channel, which C++ owns.
#[repr(C)]
pub struct ThrottleWaitCallbacks {
    /// Waits up to `timeout_ms` for the semaphore. Returns false on a timeout
    /// or an error.
    pub wait: unsafe extern "C" fn(user_data: *mut c_void, timeout_ms: u32) -> bool,
    /// Whether the GPU process is still reachable: a dead one never signals.
    pub can_send: unsafe extern "C" fn(user_data: *mut c_void) -> bool,
    /// Sends queued messages, which the GPU process may need to allow `seq`,
    /// such as the `Message::SetThrottle` of a reused entry.
    pub flush: unsafe extern "C" fn(user_data: *mut c_void),
    pub user_data: *mut c_void,
}

const WAIT_SLICE_MS: u32 = 100;

/// What `wgpu_client_throttle_wait` saw, for the profiler.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ThrottleWait {
    pub throttled: bool,
    /// When the wait started: earlier submits or frames that the GPU process
    /// hadn't received yet.
    pub in_delivery: u64,
    /// When the wait started: submits or frames that the GPU process had
    /// received but not finished.
    pub in_flight: u64,
}

/// Blocks until the GPU process allows the content process to send submit or
/// frame `seq` of the `kind` throttle with `entry`, or until it is
/// unreachable.
#[no_mangle]
pub unsafe extern "C" fn wgpu_client_throttle_wait(
    table: &ThrottleTable,
    kind: ThrottleKind,
    entry: u32,
    seq: u32,
    callbacks: ThrottleWaitCallbacks,
) -> ThrottleWait {
    let Some(shared) = table.entries.get(entry as usize) else {
        return ThrottleWait::default();
    };
    let max_in_flight = table.max_in_flight[kind as usize].load(SeqCst);
    let received = shared.received.load(SeqCst);
    let finished = shared.finished.load(SeqCst);
    let mut wait = ThrottleWait {
        in_delivery: seq.wrapping_sub(1).wrapping_sub(received).into(),
        in_flight: received.wrapping_sub(finished).into(),
        ..Default::default()
    };
    let allowed = || {
        let finished = shared.finished.load(SeqCst);
        is_allowed(finished.wrapping_add(max_in_flight), seq)
    };
    if !allowed() {
        unsafe { (callbacks.flush)(callbacks.user_data) };
        // Publish what we wait for before re-checking, so that the GPU process
        // either sees it and signals, or raised the allowance before the
        // re-check.
        table.waiting.store(waiting_word(entry, seq), SeqCst);
        while !allowed() && unsafe { (callbacks.can_send)(callbacks.user_data) } {
            let slice_start = Instant::now();
            if !unsafe { (callbacks.wait)(callbacks.user_data, WAIT_SLICE_MS) } {
                // A broken semaphore fails at once; sleep out the slice instead
                // of spinning.
                let slice = Duration::from_millis(WAIT_SLICE_MS.into());
                std::thread::sleep(slice.saturating_sub(slice_start.elapsed()));
            }
        }
        table.waiting.store(0, SeqCst);
        // A wait that ended because the GPU process is gone wasn't throttling.
        wait.throttled = allowed();
    }
    wait
}

/// What the GPU process gets with a submit or present for its profiler
/// markers. The times are raw profiler times, see `wgpu_raw_profiler_time`,
/// and all of it comes from the content process, so it is checked before use.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct MessageProfilerInfo {
    /// When the content process started the `GPUQueue.submit()` call, or the
    /// frame it presents.
    pub content_start: u64,
    /// When the content process queued the message for sending.
    pub sent_at: u64,
    pub wait: ThrottleWait,
}

impl MessageProfilerInfo {
    /// For a message that the content process is sending now.
    pub(crate) fn sent_now(content_start: u64, wait: ThrottleWait) -> MessageProfilerInfo {
        MessageProfilerInfo {
            content_start,
            sent_at: wgpu_raw_profiler_time(),
            wait,
        }
    }
}

/// A bar of a submit's or present's row, colored by its `Phase`.
#[derive(Serialize, Deserialize, Debug)]
struct PhaseMarker {
    text: String,
    phase: Phase,
    throttled: bool,
}

impl ProfilerMarker for PhaseMarker {
    fn marker_type_name() -> &'static str {
        "WebGPUPhase"
    }

    fn marker_type_display() -> MarkerSchema {
        // Labeled like text markers, which the other WebGPU rows use, so the
        // tooltip is titled with the row name.
        let mut schema = MarkerSchema::new(&[Location::MarkerChart, Location::MarkerTable]);
        schema.set_chart_label("{marker.data.text}");
        schema.set_table_label("{marker.name} - {marker.data.phase}: {marker.data.text}");
        schema.add_key_label_format("phase", "Phase", Format::String);
        schema.add_key_label_format("text", "Details", Format::String);
        schema.set_color_field("color");
        schema
    }

    fn stream_json_marker_data(&self, json_writer: &mut JSONWriter) {
        json_writer.string_property("text", &self.text);
        json_writer.string_property("phase", &self.phase.to_string());
        json_writer.string_property("color", self.phase.color(self.throttled));
    }
}

fn add_phase_marker(
    name: &str,
    phase: Phase,
    throttled: bool,
    timing: MarkerTiming,
    thread_id: MarkerThreadId,
    text: String,
) {
    gecko_profiler::add_marker(
        name,
        gecko_profiler_category!(Graphics, WebGPU),
        MarkerOptions {
            timing,
            thread_id,
            ..Default::default()
        },
        PhaseMarker {
            text,
            phase,
            throttled,
        },
    );
}

/// Validates `info`, which comes from the content process, against `start`,
/// when the GPU process started the submit or present. Returns when the
/// content and delivery phases began, each `None` if it can't be shown.
fn content_and_delivery_starts(
    info: MessageProfilerInfo,
    start: u64,
) -> (Option<u64>, Option<u64>) {
    if info.sent_at == 0 || info.sent_at > start {
        return (None, None);
    }
    let content_start = (info.content_start != 0 && info.content_start <= info.sent_at)
        .then_some(info.content_start);
    (content_start, Some(info.sent_at))
}

/// The most profiler rows that a queue's submits or a canvas's presents use.
/// Content controls the times slots are chosen by, so it could otherwise add a
/// row per submit.
const MAX_PROFILER_SLOTS: usize = 64;

/// The profiler rows of a queue's submits or a canvas's presents. Each one
/// takes the lowest row that was free before its first bar starts, so its bars
/// never overlap another's, light workloads keep to the first row, and heavy
/// ones step down in order.
#[derive(Default)]
struct ProfilerSlots {
    /// For each slot, `None` while it's in use, or when it became free.
    free_since: Vec<Option<u64>>,
}

type SharedProfilerSlots = Arc<Mutex<ProfilerSlots>>;

/// A slot taken from a `ProfilerSlots`, freed by `free`.
struct ProfilerSlot {
    slots: SharedProfilerSlots,
    slot: u32,
}

impl ProfilerSlot {
    /// Takes the lowest slot of `slots` that was free at `first_bar_start`, a
    /// raw profiler time.
    fn claim(slots: SharedProfilerSlots, first_bar_start: u64) -> ProfilerSlot {
        let slot = {
            let free_since = &mut slots.lock().unwrap().free_since;
            match free_since
                .iter()
                .position(|since| since.is_some_and(|since| since <= first_bar_start))
            {
                Some(slot) => {
                    free_since[slot] = None;
                    slot
                }
                None if free_since.len() < MAX_PROFILER_SLOTS => {
                    free_since.push(None);
                    free_since.len() - 1
                }
                // Share the last slot; its rows may then split.
                None => MAX_PROFILER_SLOTS - 1,
            }
        };
        ProfilerSlot {
            slots,
            slot: slot as u32,
        }
    }

    /// Frees the slot as of `end`, when its last bar ended.
    fn free(self, end: &ProfilerTime) {
        if let Some(since) = self
            .slots
            .lock()
            .unwrap()
            .free_since
            .get_mut(self.slot as usize)
        {
            *since = Some(end.to_raw());
        }
    }
}

/// When the first bar of a submit or present that the GPU process started at
/// `start` begins.
fn first_bar_start(info: MessageProfilerInfo, start: &ProfilerTime) -> u64 {
    let start = start.to_raw();
    match content_and_delivery_starts(info, start) {
        (Some(content_start), _) => content_start,
        (None, Some(sent_at)) => sent_at,
        (None, None) => start,
    }
}

/// The profiler row of a submit or present: its content, delivery and
/// execution bars, recorded once it ends.
struct PhaseRow {
    info: MessageProfilerInfo,
    /// Whether the thread was being profiled when the GPU process started it.
    profiled: bool,
    /// `None` if not profiled, or if its queue or canvas is gone.
    slot: Option<ProfilerSlot>,
    start: ProfilerTime,
    /// The starting thread, since it may end on another one.
    thread: MarkerThreadId,
}

impl PhaseRow {
    /// Starts the row of a submit or present that the content process sent
    /// with `info`, in one of `slots` if profiling.
    fn new(slots: Option<SharedProfilerSlots>, info: MessageProfilerInfo) -> PhaseRow {
        let start = ProfilerTime::now();
        let profiled = gecko_profiler::current_thread_is_being_profiled_for_markers();
        let slot = slots
            .filter(|_| profiled)
            .map(|slots| ProfilerSlot::claim(slots, first_bar_start(info, &start)));
        PhaseRow {
            info,
            profiled,
            slot,
            start,
            thread: MarkerThreadId::current_thread(),
        }
    }

    fn slot(&self) -> Option<u32> {
        self.slot.as_ref().map(|slot| slot.slot)
    }

    fn is_profiled(&self) -> bool {
        self.profiled && gecko_profiler::thread_is_being_profiled_for_markers(self.thread)
    }

    /// Records the bars on the row `name`, with execution ending at `end`.
    /// `label` names the submit or present, `paced` is whether its queue or
    /// canvas is paced, and `outcome` ends the execution bar's text.
    fn add_markers(&self, name: &str, label: &str, paced: bool, outcome: &str, end: &ProfilerTime) {
        let info = self.info;
        if let (content_start, Some(sent_at)) =
            content_and_delivery_starts(info, self.start.to_raw())
        {
            if let Some(content_start) = content_start {
                let wait = info.wait;
                let mut text = label.to_string();
                if paced {
                    let _ = write!(
                        text,
                        ", {} in delivery, {} in flight",
                        wait.in_delivery, wait.in_flight
                    );
                }
                if wait.throttled {
                    text.push_str(", throttled");
                }
                add_phase_marker(
                    name,
                    Phase::Content,
                    wait.throttled,
                    MarkerTiming::interval(
                        ProfilerTime::from_raw(content_start),
                        ProfilerTime::from_raw(sent_at),
                    ),
                    self.thread,
                    text,
                );
            }
            add_phase_marker(
                name,
                Phase::Delivery,
                false,
                MarkerTiming::interval(ProfilerTime::from_raw(sent_at), self.start.clone()),
                self.thread,
                label.to_string(),
            );
        }
        add_phase_marker(
            name,
            Phase::Execution,
            false,
            MarkerTiming::interval(self.start.clone(), end.clone()),
            self.thread,
            format!("{label}, {outcome}"),
        );
    }

    /// Frees the slot as of `end`, when the row's last bar ended.
    fn free(&mut self, end: &ProfilerTime) {
        if let Some(slot) = self.slot.take() {
            slot.free(end);
        }
    }
}

/// A `PWebGPU` actor pair, which both of its processes can name. Queue and
/// canvas ids repeat between actors, which share the GPU process's threads, so
/// rows are named by actor first.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ProfilerActor {
    /// The content process's pid, which the profiler shows for its tracks.
    pub pid: u32,
    /// The content process's `GeckoChildID`, unlike pids never reused.
    pub child_id: u32,
    /// The `PCanvasManager` id, one per content process thread.
    pub manager_id: u32,
    /// The actor's negated `IProtocol::Id()`, which is always negative since
    /// only content creates `PWebGPU` actors.
    pub actor_id: u64,
}

/// The ids that grow with time come first, zero-padded since the marker chart
/// sorts rows as text, so that actors sort roughly in creation order. The pid
/// comes last since it doesn't grow, and the other ids are already unique.
impl fmt::Display for ProfilerActor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:03}.{:02}.{:02} p{}",
            self.child_id, self.manager_id, self.actor_id, self.pid
        )
    }
}

/// The WebGPU profiler rows of an actor, in the order the marker chart shows
/// them. C++ records some of them, with names from `wgpu_profiler_row_name`.
#[repr(C)]
#[derive(Clone, Copy)]
pub enum ProfilerRow {
    SendMessages,
    RecvMessages,
    /// Followed by the queue and the `ProfilerSlot`.
    Submit,
    SubmitsInFlight,
    SubmitLimitReached,
    /// Followed by the canvas and the `ProfilerSlot`.
    Present,
    FramesInFlight,
    FrameLimitReached,
}

impl ProfilerRow {
    /// The marker chart sorts rows by name, and circled digits sort in order.
    fn label(self) -> &'static str {
        match self {
            ProfilerRow::SendMessages => "① SendMessages",
            ProfilerRow::RecvMessages => "② RecvMessages",
            ProfilerRow::Submit => "③ Submit",
            ProfilerRow::SubmitsInFlight => "④ Submits in flight",
            ProfilerRow::SubmitLimitReached => "⑤ Submit limit reached",
            ProfilerRow::Present => "⑥ Present",
            ProfilerRow::FramesInFlight => "⑦ Frames in flight",
            ProfilerRow::FrameLimitReached => "⑧ Frame limit reached",
        }
    }
}

/// `row` of `actor`. The actor comes first, so that each actor's rows sort
/// together.
fn profiler_row_name(actor: ProfilerActor, row: ProfilerRow) -> String {
    format!("WebGPU: {actor} {}", row.label())
}

/// Writes the name of `actor`'s `row` to `name`.
#[no_mangle]
pub extern "C" fn wgpu_profiler_row_name(
    actor: ProfilerActor,
    row: ProfilerRow,
    name: &mut nsACString,
) {
    name.assign(&profiler_row_name(actor, row));
}

/// Which part of a submit or present a bar shows.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Phase {
    /// The content process's part, until it queues the message for sending:
    /// the `GPUQueue.submit()` call, including any throttling, or the frame
    /// from the `getCurrentTexture()` that started it, including any
    /// throttling, to presenting it.
    Content,
    /// From the content process queuing it, through the IPC send, until the
    /// GPU process starts it.
    Delivery,
    /// From the GPU process starting it until the GPU finishes a submit, or
    /// until a present's frame is ready for the compositor: once the GPU has
    /// finished the frame's last submit for a shared texture, or once the
    /// pixels are read back otherwise.
    Execution,
}

impl Phase {
    /// A graph color name for the marker chart.
    fn color(self, throttled: bool) -> &'static str {
        match self {
            Phase::Content if throttled => "yellow",
            Phase::Content => "teal",
            Phase::Delivery => "grey",
            Phase::Execution => "blue",
        }
    }
}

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

fn queue_profiler_name(actor: ProfilerActor, row: ProfilerRow, queue_id: id::QueueId) -> String {
    format!(
        "{} ({})",
        profiler_row_name(actor, row),
        QueueLabel(queue_id)
    )
}

fn canvas_profiler_name(
    actor: ProfilerActor,
    row: ProfilerRow,
    canvas_id: RemoteTextureOwnerId,
) -> String {
    format!("{} (canvas {})", profiler_row_name(actor, row), canvas_id.0)
}

/// Zero-padded since rows sort by name.
fn push_slot(name: &mut String, slot: Option<u32>) {
    if let Some(slot) = slot {
        let _ = write!(name, " #{slot:02}");
    }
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
/// attaches these to messages as `MessageProfilerInfo`.
#[no_mangle]
pub extern "C" fn wgpu_raw_profiler_time() -> u64 {
    if gecko_profiler::is_active() {
        ProfilerTime::now().to_raw()
    } else {
        0
    }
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
    /// Creates the shared memory of a `ThrottleTable` and its semaphore, and
    /// sends them to the content process. Returns null on failure.
    fn wgpu_parent_create_throttle_table(parent: WebGPUParentPtr) -> *mut c_void;
    fn wgpu_parent_throttle_table_memory(table: *mut c_void) -> *const c_void;
    /// Wakes the content process. May be called on any thread.
    fn wgpu_parent_throttle_table_signal(table: *mut c_void);
    fn wgpu_parent_throttle_table_delete(table: *mut c_void);
}

struct EntryOwners {
    last_generation: u64,
    /// For each entry, the generation of the `Pacer` that owns it, or 0.
    generations: Vec<u64>,
}

/// The GPU-process end of an actor's `ThrottleTable` and its semaphore, which
/// C++ owns, shared by the actor's pacers.
pub(crate) struct ThrottleTableIpc {
    object: *mut c_void,
    /// Valid until `object` is deleted.
    table: *const ThrottleTable,
    /// The GPU process's copy of `ThrottleTable::max_in_flight`.
    max_in_flight: [u32; 2],
    /// The content process reuses entries, maybe while a dropped throttle's
    /// work still finishes, so only an entry's latest pacer may write it.
    owners: Mutex<EntryOwners>,
}

// SAFETY: C++ allows signaling and deleting on any thread, and the table is
// only accessed through atomics.
unsafe impl Send for ThrottleTableIpc {}
unsafe impl Sync for ThrottleTableIpc {}

impl ThrottleTableIpc {
    /// Returns `None`, after which nothing is paced, if both limits are off or
    /// the setup fails. Must be called on the `WebGPUParent`'s thread.
    pub(crate) fn new(parent: WebGPUParentPtr) -> Option<ThrottleTableIpc> {
        let max_in_flight = [
            static_prefs::pref!("dom.webgpu.max-in-flight-submits-per-queue"),
            static_prefs::pref!("dom.webgpu.max-frames-in-flight-per-canvas"),
        ];
        if max_in_flight == [0, 0] {
            return None;
        }
        let object = unsafe { wgpu_parent_create_throttle_table(parent) };
        if object.is_null() {
            return None;
        }
        let ipc = ThrottleTableIpc {
            object,
            table: unsafe { wgpu_parent_throttle_table_memory(object) }.cast(),
            max_in_flight,
            owners: Mutex::new(EntryOwners {
                last_generation: 0,
                generations: vec![0; THROTTLE_TABLE_CAPACITY],
            }),
        };
        // The content process reads these only once it has a device, which
        // the GPU process reports after this.
        for (shared, max) in ipc.table().max_in_flight.iter().zip(max_in_flight) {
            shared.store(max, SeqCst);
        }
        Some(ipc)
    }

    fn table(&self) -> &ThrottleTable {
        unsafe { &*self.table }
    }

    fn max_in_flight(&self, kind: ThrottleKind) -> Option<NonZeroU32> {
        NonZeroU32::new(self.max_in_flight[kind as usize])
    }

    /// Takes `entry` over for a new pacer, resetting it. Returns the pacer's
    /// generation, or `None` if `entry` is out of range.
    fn claim(&self, entry: u32) -> Option<u64> {
        let mut owners = self.owners.lock().unwrap();
        let owners = &mut *owners;
        let owner = owners.generations.get_mut(entry as usize)?;
        owners.last_generation += 1;
        *owner = owners.last_generation;
        let shared = &self.table().entries[entry as usize];
        shared.received.store(0, SeqCst);
        shared.finished.store(0, SeqCst);
        Some(owners.last_generation)
    }

    /// Publishes the counts of the pacer of `generation` to `entry`, if it
    /// still owns it, and wakes the content process if it waits for a seq
    /// within `allowed`. Seqs and counts are truncated to `u32`.
    fn update(&self, entry: u32, generation: u64, received: u64, finished: u64, allowed: u64) {
        let owners = self.owners.lock().unwrap();
        if owners.generations.get(entry as usize) != Some(&generation) {
            return;
        }
        let table = self.table();
        let shared = &table.entries[entry as usize];
        shared.received.store(received as u32, SeqCst);
        shared.finished.store(finished as u32, SeqCst);

        let waiting = table.waiting.load(SeqCst);
        if waiting & WAITING != 0
            && (waiting & !WAITING) >> 32 == u64::from(entry)
            && is_allowed(allowed as u32, waiting as u32)
            && table
                .waiting
                .compare_exchange(waiting, 0, SeqCst, SeqCst)
                .is_ok()
        {
            unsafe { wgpu_parent_throttle_table_signal(self.object) }
        }
    }
}

impl Drop for ThrottleTableIpc {
    fn drop(&mut self) {
        unsafe { wgpu_parent_throttle_table_delete(self.object) }
    }
}

struct PacerState {
    received: u64,
    finished: u64,
    /// Since when the content process can't send another, or `None`.
    throttled_since: Option<ProfilerTime>,
    in_flight_markers: CountMarkers,
}

/// Keeps the content process within a limit of submits on a queue, or frames
/// on a canvas, that it has sent but the GPU hasn't finished. Keeps only
/// counts, so a hostile content process can't grow it.
pub(crate) struct Pacer {
    table: Arc<ThrottleTableIpc>,
    entry: u32,
    generation: u64,
    max_in_flight: NonZeroU32,
    unit: &'static str,
    limit_row: String,
    /// The thread markers are attributed to, since some are recorded elsewhere.
    thread: MarkerThreadId,
    state: Mutex<PacerState>,
}

impl Pacer {
    /// Paces `actor`'s `target` with `entry` of `table`, which the content
    /// process chose. Returns `None`, after which `target` is simply unpaced,
    /// if its limit is off or `entry` is out of range. Must be called on the
    /// `WebGPUParent`'s thread.
    pub(crate) fn new(
        table: Arc<ThrottleTableIpc>,
        actor: ProfilerActor,
        target: ThrottleTarget,
        entry: u32,
    ) -> Option<Arc<Pacer>> {
        let max_in_flight = table.max_in_flight(target.kind())?;
        let generation = table.claim(entry)?;
        let (unit, in_flight_row, limit_row) = match target {
            ThrottleTarget::Submits(queue_id) => (
                "submits in flight",
                queue_profiler_name(actor, ProfilerRow::SubmitsInFlight, queue_id),
                queue_profiler_name(actor, ProfilerRow::SubmitLimitReached, queue_id),
            ),
            ThrottleTarget::Frames(canvas_id) => (
                "frames in flight",
                canvas_profiler_name(actor, ProfilerRow::FramesInFlight, canvas_id),
                canvas_profiler_name(actor, ProfilerRow::FrameLimitReached, canvas_id),
            ),
        };
        let thread = MarkerThreadId::current_thread();
        let pacer = Pacer {
            table,
            entry,
            generation,
            max_in_flight,
            unit,
            limit_row,
            thread,
            state: Mutex::new(PacerState {
                received: 0,
                finished: 0,
                throttled_since: None,
                in_flight_markers: CountMarkers::new(in_flight_row, unit, thread),
            }),
        };
        pacer.update_allowance(&mut pacer.state.lock().unwrap());
        Some(Arc::new(pacer))
    }

    /// Counts a submit or frame as received, in the order the content process
    /// sent them, and returns its number.
    fn on_received(&self) -> u64 {
        let mut state = self.state.lock().unwrap();
        state.received += 1;
        let in_flight = state.received - state.finished;
        state.in_flight_markers.set(in_flight);
        self.update_allowance(&mut state);
        state.received
    }

    /// May be called on any thread, once per received submit or frame, in any
    /// order.
    fn on_done(&self) {
        let mut state = self.state.lock().unwrap();
        state.finished += 1;
        let in_flight = state.received - state.finished;
        state.in_flight_markers.set(in_flight);
        self.update_allowance(&mut state);
    }

    fn update_allowance(&self, state: &mut PacerState) {
        let allowed = state.finished + u64::from(self.max_in_flight.get());
        if state.received < allowed {
            self.end_throttle(state);
        } else if state.throttled_since.is_none() {
            state.throttled_since = Some(ProfilerTime::now());
        }
        self.table.update(
            self.entry,
            self.generation,
            state.received,
            state.finished,
            allowed,
        );
    }

    fn end_throttle(&self, state: &mut PacerState) {
        let Some(since) = state.throttled_since.take() else {
            return;
        };
        if !gecko_profiler::thread_is_being_profiled_for_markers(self.thread) {
            return;
        }
        add_interval_marker(
            &self.limit_row,
            MarkerTiming::interval_until_now_from(since),
            self.thread,
            &format!("{} limit ({})", self.unit, self.max_in_flight),
        );
    }
}

/// A submit or frame received by a `Pacer`, which it counts as done once
/// dropped.
struct PacedItem {
    pacer: Arc<Pacer>,
    seq: u64,
}

impl PacedItem {
    fn received(pacer: Arc<Pacer>) -> PacedItem {
        let seq = pacer.on_received();
        PacedItem { pacer, seq }
    }
}

impl Drop for PacedItem {
    fn drop(&mut self) {
        self.pacer.on_done();
    }
}

/// Which running submit finishes each canvas's presented frame, for presents
/// of shared textures. Keeps state only for running submits and canvases with a
/// live swap chain, so a hostile content process can't grow it.
#[derive(Default)]
struct FrameEnds {
    /// Numbers the submits that render to a canvas.
    submits: u64,
    /// For each canvas, its last submit since it last presented, or 0.
    last_submits: HashMap<RemoteTextureOwnerId, u64>,
    /// The running submits that render to a canvas, with the presents whose
    /// frames they finish.
    running: HashMap<u64, Vec<Box<PresentGuard>>>,
}

type SharedFrameEnds = Arc<Mutex<FrameEnds>>;

impl FrameEnds {
    /// Returns the submit's number, or `None` if it renders to no canvas.
    fn on_submit(&mut self, canvases: &[RemoteTextureOwnerId]) -> Option<u64> {
        if canvases.is_empty() {
            return None;
        }
        self.submits += 1;
        let seq = self.submits;
        self.running.insert(seq, Vec::new());
        for &canvas_id in canvases {
            self.last_submits.insert(canvas_id, seq);
        }
        Some(seq)
    }

    /// Holds `guard` until its canvas's last submit is done. Returns it if that
    /// is already done, or there is none, for the caller to drop outside the
    /// lock.
    fn on_present(&mut self, guard: Box<PresentGuard>) -> Option<Box<PresentGuard>> {
        let Some(last_submit) = self
            .last_submits
            .get_mut(&guard.canvas_id)
            .map(std::mem::take)
        else {
            return Some(guard);
        };
        let Some(guards) = self.running.get_mut(&last_submit) else {
            return Some(guard);
        };
        // Checking for the canvas keeps each list within the number of
        // canvases.
        if guards.iter().any(|held| held.canvas_id == guard.canvas_id) {
            return Some(guard);
        }
        guards.push(guard);
        None
    }

    /// Returns the presents whose frames submit `seq` finished, for the caller
    /// to drop outside the lock.
    fn on_submit_done(&mut self, seq: u64) -> Vec<Box<PresentGuard>> {
        self.running.remove(&seq).unwrap_or_default()
    }
}

/// The pacing and profiler state of a live queue.
#[derive(Clone, Default)]
pub(crate) struct QueuePacing {
    /// `None` until the content process asks for the queue's submits to be
    /// paced, which it may never do.
    pub(crate) submit_pacer: Option<Arc<Pacer>>,
    profiler_slots: SharedProfilerSlots,
    frame_ends: SharedFrameEnds,
}

/// The pacing and profiler state of a live swap chain.
#[derive(Clone, Default)]
pub(crate) struct CanvasPacing {
    /// `None` until the content process asks for the canvas's frames to be
    /// paced, which it may never do.
    pub(crate) frame_pacer: Option<Arc<Pacer>>,
    profiler_slots: SharedProfilerSlots,
}

/// Records a present's row, and counts its frame as done, when dropped. C++
/// owns it, from `wgpu_server_present_guard_new` until the present's frame is
/// ready or the present fails, and then drops it with
/// `wgpu_server_present_guard_drop`, or hands it to
/// `wgpu_server_present_guard_drop_after_frame`.
pub struct PresentGuard {
    actor: ProfilerActor,
    canvas_id: RemoteTextureOwnerId,
    remote_texture_id: u64,
    /// `None` if the present failed before finding its swap chain, since only
    /// C++ knows the queue.
    queue_id: Option<id::QueueId>,
    /// `None` if the canvas's frames aren't paced.
    paced: Option<PacedItem>,
    row: PhaseRow,
}

/// Starts a present of `remote_texture_id` on `canvas_id`, which the content
/// process sent with `info`. Must be called on the `WebGPUParent`'s thread.
#[no_mangle]
pub extern "C" fn wgpu_server_present_guard_new(
    global: &Global,
    canvas_id: RemoteTextureOwnerId,
    remote_texture_id: RemoteTextureId,
    info: MessageProfilerInfo,
) -> Box<PresentGuard> {
    let (frame_pacer, slots) = match global.canvas_pacing(canvas_id) {
        Some(pacing) => (pacing.frame_pacer, Some(pacing.profiler_slots)),
        None => (None, None),
    };
    let row = PhaseRow::new(slots, info);
    Box::new(PresentGuard {
        actor: global.profiler_actor(),
        canvas_id,
        remote_texture_id: remote_texture_id.0,
        queue_id: None,
        paced: frame_pacer.map(PacedItem::received),
        row,
    })
}

impl Drop for PresentGuard {
    fn drop(&mut self) {
        let end = ProfilerTime::now();
        if self.row.is_profiled() {
            let mut name = canvas_profiler_name(self.actor, ProfilerRow::Present, self.canvas_id);
            push_slot(&mut name, self.row.slot());
            let label = match &self.paced {
                Some(paced) => format!("frame #{}", paced.seq),
                None => "present".to_string(),
            };
            let mut outcome = format!("remote texture {}", self.remote_texture_id);
            if let Some(queue_id) = self.queue_id {
                let _ = write!(outcome, ", {}", QueueLabel(queue_id));
            }
            self.row
                .add_markers(&name, &label, self.paced.is_some(), &outcome, &end);
        }
        self.row.free(&end);
    }
}

#[no_mangle]
pub extern "C" fn wgpu_server_present_guard_set_queue(
    guard: &mut PresentGuard,
    queue_id: id::QueueId,
) {
    guard.queue_id = Some(queue_id);
}

/// Drops `guard` once the GPU has finished its frame's last submit, or now if
/// that is done or its queue is unknown.
#[no_mangle]
pub extern "C" fn wgpu_server_present_guard_drop_after_frame(
    global: &Global,
    guard: Box<PresentGuard>,
) {
    let Some(pacing) = guard
        .queue_id
        .and_then(|queue_id| global.queue_pacing(queue_id))
    else {
        return;
    };
    let guard = pacing.frame_ends.lock().unwrap().on_present(guard);
    drop(guard);
}

#[no_mangle]
pub extern "C" fn wgpu_server_present_guard_drop(guard: Option<Box<PresentGuard>>) {
    drop(guard);
}

/// Forgets `canvas`, whose swap chain on `queue_id` is gone.
#[no_mangle]
pub extern "C" fn wgpu_server_queue_canvas_dropped(
    global: &Global,
    queue_id: id::QueueId,
    canvas: RemoteTextureOwnerId,
) {
    if let Some(pacing) = global.queue_pacing(queue_id) {
        pacing
            .frame_ends
            .lock()
            .unwrap()
            .last_submits
            .remove(&canvas);
    }
}

/// Reports from `Drop` so that submits that never reach the GPU, and poll tasks
/// dropped without running, also end.
pub(crate) struct QueueSubmitGuard {
    actor: ProfilerActor,
    queue_id: id::QueueId,
    /// `None` if the queue's submits aren't paced.
    paced: Option<PacedItem>,
    /// The number `FrameEnds` gave the submit, if it renders to a canvas.
    frame_end: Option<(SharedFrameEnds, u64)>,
    row: PhaseRow,
    /// `None` until the submission reaches the GPU.
    submission_index: Option<wgc::SubmissionIndex>,
}

impl QueueSubmitGuard {
    /// Starts a submit on `actor`'s `queue_id` that renders to `canvases`,
    /// sent by the content process with `info`. `pacing` is `None` if the
    /// queue is gone. Call this in the order the content process sent the
    /// submits.
    pub(crate) fn new(
        actor: ProfilerActor,
        queue_id: id::QueueId,
        pacing: Option<QueuePacing>,
        canvases: &[RemoteTextureOwnerId],
        info: MessageProfilerInfo,
    ) -> Self {
        let (submit_pacer, slots, frame_ends) = match pacing {
            Some(pacing) => (
                pacing.submit_pacer,
                Some(pacing.profiler_slots),
                Some(pacing.frame_ends),
            ),
            None => (None, None, None),
        };
        let row = PhaseRow::new(slots, info);
        let frame_end = frame_ends.and_then(|frame_ends| {
            let seq = frame_ends.lock().unwrap().on_submit(canvases)?;
            Some((frame_ends, seq))
        });
        QueueSubmitGuard {
            actor,
            queue_id,
            paced: submit_pacer.map(PacedItem::received),
            frame_end,
            row,
            submission_index: None,
        }
    }

    pub(crate) fn submitted(&mut self, submission_index: wgc::SubmissionIndex) {
        self.submission_index = Some(submission_index);
    }
}

impl Drop for QueueSubmitGuard {
    fn drop(&mut self) {
        let end = ProfilerTime::now();
        if self.row.is_profiled() {
            let mut name = queue_profiler_name(self.actor, ProfilerRow::Submit, self.queue_id);
            push_slot(&mut name, self.row.slot());
            let label = match &self.paced {
                Some(paced) => format!("submit #{}", paced.seq),
                None => "submit".to_string(),
            };
            let outcome = match self.submission_index {
                Some(index) => format!("wgpu submission {index}"),
                None => "failed".to_string(),
            };
            self.row
                .add_markers(&name, &label, self.paced.is_some(), &outcome, &end);
        }
        self.row.free(&end);
        if let Some((frame_ends, seq)) = &self.frame_end {
            let guards = frame_ends.lock().unwrap().on_submit_done(*seq);
            drop(guards);
        }
    }
}
