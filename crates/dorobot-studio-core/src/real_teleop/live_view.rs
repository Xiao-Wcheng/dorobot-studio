//! Shared non-Rerun LiveView types, latency window, and launcher registry.
//!
//! `plugins/orchestration` registers its Rerun-backed `LiveView` implementation when
//! built with `--features rerun`; without Rerun, `start_live_view` returns a clean
//! `LiveViewStatus::Failed("This build does not include Rerun")` handle.

use crate::arp_backend::JointGroup;
use crate::i18n::Language;
use std::{
    collections::VecDeque,
    fmt,
    sync::OnceLock,
    time::{Duration, Instant},
};

/// How long a latency sample counts towards the p95.
pub const LATENCY_WINDOW: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
pub struct LiveViewConfig {
    pub device_id: String,
    pub robot_id: String,
    pub joint_names: Vec<String>,
    pub control_groups: Vec<JointGroup>,
    pub cameras: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointKind {
    State,
    Action,
}

pub fn joint_group_of(joint: &str, groups: &[JointGroup]) -> String {
    if let Some(group) = groups
        .iter()
        .find(|group| group.joints.iter().any(|name| name == joint))
    {
        return group.name.clone();
    }
    match joint.split_once('_') {
        Some((prefix, _)) if !prefix.is_empty() => prefix.to_string(),
        _ => "all".to_string(),
    }
}

pub fn joint_entity(group: &str, joint: &str, kind: JointKind) -> String {
    let kind = match kind {
        JointKind::State => "state",
        JointKind::Action => "action",
    };
    format!("joints/{group}/{joint}/{kind}")
}

#[derive(Debug, Default)]
pub struct LatencyWindow {
    samples: VecDeque<(Instant, f64)>,
}

impl LatencyWindow {
    pub fn push(&mut self, ms: f64, now: Instant) {
        self.expire(now);
        self.samples.push_back((now, ms));
    }

    pub fn expire(&mut self, now: Instant) {
        let Some(cutoff) = now.checked_sub(LATENCY_WINDOW) else {
            return;
        };
        while self.samples.front().is_some_and(|(at, _)| *at <= cutoff) {
            self.samples.pop_front();
        }
    }

    pub fn p95(&self) -> Option<f64> {
        let mut values: Vec<f64> = self.samples.iter().map(|(_, ms)| *ms).collect();
        values.sort_by(f64::total_cmp);
        let rank = (values.len() * 95).div_ceil(100);
        values.get(rank.checked_sub(1)?).copied()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LiveViewStatus {
    Starting,
    Running {
        viewer: String,
        latency_p95_ms: Option<f64>,
    },
    Failed(String),
}

impl LiveViewStatus {
    pub fn localized(&self, language: Language) -> String {
        if language == Language::English {
            return self.to_string();
        }
        match self {
            LiveViewStatus::Starting => "实时视图 · 正在启动 Rerun…".into(),
            LiveViewStatus::Running {
                viewer,
                latency_p95_ms: Some(ms),
            } => format!("实时视图 · {viewer} · P95 延迟 {ms:.0} ms"),
            LiveViewStatus::Running {
                viewer,
                latency_p95_ms: None,
            } => format!("实时视图 · {viewer} · 等待遥测数据"),
            LiveViewStatus::Failed(error) => format!("实时视图：{error}"),
        }
    }
}

impl fmt::Display for LiveViewStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LiveViewStatus::Starting => write!(f, "Live view · starting Rerun…"),
            LiveViewStatus::Running {
                viewer,
                latency_p95_ms: Some(ms),
            } => write!(f, "Live view · {viewer} · latency p95 {ms:.0} ms"),
            LiveViewStatus::Running {
                viewer,
                latency_p95_ms: None,
            } => write!(f, "Live view · {viewer} · waiting for telemetry"),
            LiveViewStatus::Failed(error) => write!(f, "Live view: {error}"),
        }
    }
}

pub trait LiveViewHandle: Send {
    fn status(&self) -> LiveViewStatus;
    fn shutdown(self: Box<Self>);
}

pub type LiveViewLauncher = fn(zenoh::Session, LiveViewConfig) -> Box<dyn LiveViewHandle>;

static LAUNCHER: OnceLock<LiveViewLauncher> = OnceLock::new();

pub fn register_live_view_launcher(launcher: LiveViewLauncher) {
    let _ = LAUNCHER.set(launcher);
}

struct UnavailableLiveView;

impl LiveViewHandle for UnavailableLiveView {
    fn status(&self) -> LiveViewStatus {
        LiveViewStatus::Failed("This build does not include Rerun".into())
    }
    fn shutdown(self: Box<Self>) {}
}

pub fn start_live_view(session: zenoh::Session, config: LiveViewConfig) -> Box<dyn LiveViewHandle> {
    if let Some(launcher) = LAUNCHER.get() {
        launcher(session, config)
    } else {
        let _ = (session, config);
        Box::new(UnavailableLiveView)
    }
}
