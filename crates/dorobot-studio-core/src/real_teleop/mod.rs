//! Shared real-hardware G1 teleop, ARP safety, Zenoh recorder, and LiveView core.
//!
//! Sunk from `plugins/orchestration` so `dorobot-robotics-ui` (`Training -> Capture`,
//! `EnvironmentMode::Real`) and `plugins/orchestration` share one exact safety kernel
//! with zero circular dependencies and zero test deletion.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;

pub const ROBOT_STATE_FRESH: Duration = Duration::from_secs(2);

pub mod connection;
pub mod controller;
pub mod live_preview;
pub mod live_view;
pub mod safety;

static OPEN_REAL_CAPTURE: AtomicBool = AtomicBool::new(false);
static OPEN_SIM_CAPTURE: AtomicBool = AtomicBool::new(false);
static OPEN_TRAINING_LOCAL_ACT: AtomicBool = AtomicBool::new(false);
static OPEN_DATA_WORKSPACE_REQUESTED: AtomicBool = AtomicBool::new(false);
static OPEN_ROBOT_HW_CALIBRATION: AtomicBool = AtomicBool::new(false);
static OPEN_ROBOT_HW_CALIBRATION_TAB: AtomicBool = AtomicBool::new(false);
static REAL_CAPTURE_ACTIVE: AtomicBool = AtomicBool::new(false);
// 0 = none, 1 = real (false), 2 = sim (true)
static SYNC_HOST_SIMULATION_MODE: AtomicU8 = AtomicU8::new(0);
// 0 = inactive/not-capture, 1 = real (false), 2 = sim (true)
static CAPTURE_EFFECTIVE_ENV: AtomicU8 = AtomicU8::new(0);

/// Cross-crate navigation hint requested by `dorobot-flex` when the user clicks
/// `REAL / 20T -> 2. Real Capture`, consumed by `RoboticsPanel::sync`.
/// Does NOT optimistically mutate `REAL_CAPTURE_ACTIVE`; the Capture panel publishes
/// the effective mode only after validation succeeds.
pub fn request_open_real_capture() {
    OPEN_SIM_CAPTURE.store(false, Ordering::Release);
    OPEN_REAL_CAPTURE.store(true, Ordering::Release);
}

pub fn take_open_real_capture_request() -> bool {
    OPEN_REAL_CAPTURE.swap(false, Ordering::AcqRel)
}

/// Cross-crate navigation hint requested by `dorobot-flex` when the user clicks
/// topbar `SIM` while already inside `Training -> Capture` (in-place switch).
/// Does NOT optimistically mutate `REAL_CAPTURE_ACTIVE`; the Capture panel publishes
/// the effective mode only after validation succeeds.
pub fn request_open_sim_capture() {
    OPEN_REAL_CAPTURE.store(false, Ordering::Release);
    OPEN_SIM_CAPTURE.store(true, Ordering::Release);
}

pub fn take_open_sim_capture_request() -> bool {
    OPEN_SIM_CAPTURE.swap(false, Ordering::AcqRel)
}

/// Publish a validated or rolled-back SIM/REAL mode so `dorobot-flex` keeps the
/// backend workflow and topbar mode pill synchronized with the Capture panel.
pub fn sync_host_simulation_mode(sim: bool) {
    SYNC_HOST_SIMULATION_MODE.store(if sim { 2 } else { 1 }, Ordering::Release);
}

pub fn take_host_simulation_mode_sync() -> Option<bool> {
    match SYNC_HOST_SIMULATION_MODE.swap(0, Ordering::AcqRel) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Record the effective SIM/REAL mode currently displayed by `Training -> Capture`
/// (`None` when Capture is not the active section).
pub fn set_capture_effective_sim_mode(mode: Option<bool>) {
    let encoded = match mode {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CAPTURE_EFFECTIVE_ENV.store(encoded, Ordering::Release);
}

pub fn capture_effective_sim_mode() -> Option<bool> {
    match CAPTURE_EFFECTIVE_ENV.load(Ordering::Acquire) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Cross-panel handoff from Data workspace (`use_training`) to unified `采集与训练 → 策略训练 (本机直训)`.
pub fn open_training_local_act() {
    OPEN_TRAINING_LOCAL_ACT.store(true, Ordering::Release);
}

pub fn take_open_training_local_act_request() -> bool {
    OPEN_TRAINING_LOCAL_ACT.swap(false, Ordering::AcqRel)
}

/// Signal the host shell to navigate to the Data workspace after `NexusIntent::OpenSavedDataset`.
pub fn request_open_data_workspace() {
    OPEN_DATA_WORKSPACE_REQUESTED.store(true, Ordering::Release);
}

pub fn take_open_data_workspace_request() -> bool {
    OPEN_DATA_WORKSPACE_REQUESTED.swap(false, Ordering::AcqRel)
}

/// Cross-panel handoff from `采集与训练 → 采集 [USB 串口臂直录]` to `机器人 → 硬件标定与镜像`.
pub fn open_robot_hw_calibration() {
    OPEN_ROBOT_HW_CALIBRATION.store(true, Ordering::Release);
}

pub fn take_open_robot_hw_calibration_request() -> bool {
    OPEN_ROBOT_HW_CALIBRATION.swap(false, Ordering::AcqRel)
}

/// Secondary tab hint consumed by `RobotManagerPanel::sync` to land on `HwTools / Calibration`.
pub fn open_robot_hw_calibration_tab() {
    OPEN_ROBOT_HW_CALIBRATION_TAB.store(true, Ordering::Release);
}

pub fn take_open_robot_hw_calibration_tab_request() -> bool {
    OPEN_ROBOT_HW_CALIBRATION_TAB.swap(false, Ordering::AcqRel)
}

/// Tracks whether `Training -> Capture` is currently showing `EnvironmentMode::Real`
/// so the host workflow bar highlights `2. Real Capture` instead of `3. Policy Train`.
pub fn set_real_capture_active(active: bool) {
    REAL_CAPTURE_ACTIVE.store(active, Ordering::Release);
}

pub fn is_real_capture_active() -> bool {
    REAL_CAPTURE_ACTIVE.load(Ordering::Acquire)
}
