//! Zenoh `openrobot/v1/robots/*/presence` discovery with fail-closed duplicate `boot_id` guard.

use crate::fleet_registry::normalize_zenoh_endpoint;
use crate::live_status::diagnostics_history::{metrics_key, subscribe_four_layer_metrics, FourLayerMetrics};
use crate::robot_state::VendorLowStateSnapshot;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use zenoh::Wait;

pub const PRESENCE_TOPIC_PATTERN: &str = "openrobot/v1/robots/*/presence";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredRobotPresence {
    pub robot_id: String,
    #[serde(default)]
    pub model: String,
    pub boot_id: String,
    pub arp_ws_url: String,
    #[serde(default)]
    pub zenoh_endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mac_address: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DuplicateRobotsError {
    pub robot_id: String,
    pub endpoints: Vec<(String, String)>,
}

impl std::fmt::Display for DuplicateRobotsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Duplicate robot_id '{}' announced by conflicting boot_id/endpoints: {:?}",
            self.robot_id, self.endpoints
        )
    }
}

impl std::error::Error for DuplicateRobotsError {}

pub fn parse_presence_payload(bytes: &[u8]) -> Result<DiscoveredRobotPresence, String> {
    let p: DiscoveredRobotPresence =
        serde_json::from_slice(bytes).map_err(|e| format!("invalid presence JSON: {e}"))?;
    if p.robot_id.trim().is_empty() {
        return Err("presence payload missing robot_id".into());
    }
    if p.boot_id.trim().is_empty() {
        return Err("presence payload missing boot_id".into());
    }
    if p.arp_ws_url.trim().is_empty() {
        return Err("presence payload missing arp_ws_url".into());
    }
    Ok(p)
}

/// Deduplicate identical `(robot_id, boot_id, arp_ws_url)` announcements and fail closed
/// with `DuplicateRobotsError` whenever two distinct `boot_id` or `arp_ws_url` claim the same `robot_id`.
pub fn reconcile_presence_announcements(
    items: Vec<DiscoveredRobotPresence>,
) -> Result<Vec<DiscoveredRobotPresence>, DuplicateRobotsError> {
    let mut by_id: BTreeMap<String, Vec<DiscoveredRobotPresence>> = BTreeMap::new();
    for item in items {
        by_id.entry(item.robot_id.clone()).or_default().push(item);
    }
    let mut out = Vec::new();
    for (robot_id, list) in by_id {
        let mut unique_identities: Vec<(String, String)> = Vec::new();
        for p in &list {
            let pair = (p.boot_id.clone(), p.arp_ws_url.clone());
            if !unique_identities.contains(&pair) {
                unique_identities.push(pair);
            }
        }
        if unique_identities.len() > 1 {
            return Err(DuplicateRobotsError {
                robot_id,
                endpoints: unique_identities,
            });
        }
        if let Some(first) = list.into_iter().next() {
            out.push(first);
        }
    }
    Ok(out)
}

/// Query `openrobot/v1/robots/*/presence` on the specified Zenoh router endpoint.
pub fn scout_zenoh_presence(
    router_endpoint: &str,
    timeout: Duration,
) -> Result<Vec<DiscoveredRobotPresence>, String> {
    let mut cfg = zenoh::Config::default();
    let ep = router_endpoint.trim();
    if !ep.is_empty() {
        cfg.insert_json5("connect/endpoints", &format!("[\"{ep}\"]"))
            .map_err(|e| format!("zenoh endpoint config: {e}"))?;
    }
    let session = zenoh::open(cfg)
        .wait()
        .map_err(|e| format!("zenoh open: {e}"))?;
    let replies = session
        .get(PRESENCE_TOPIC_PATTERN)
        .timeout(timeout)
        .wait()
        .map_err(|e| format!("zenoh get presence: {e}"))?;
    let mut found = Vec::new();
    while let Ok(reply) = replies.recv() {
        if let Ok(sample) = reply.result() {
            let bytes = sample.payload().to_bytes();
            if let Ok(parsed) = parse_presence_payload(&bytes) {
                found.push(parsed);
            }
        }
    }
    let _ = session.close().wait();
    reconcile_presence_announcements(found).map_err(|e| e.to_string())
}

/// Live telemetry event emitted by [`LiveRobotTelemetryWorker`].
#[derive(Clone, Debug)]
pub enum LiveTelemetryEvent {
    Connected { robot_id: String, endpoint: String },
    FourLayer(FourLayerMetrics),
    LowState(VendorLowStateSnapshot),
    Error(String),
}

/// Read-only background Zenoh worker subscribing to:
/// - `robot/<robot_id>/diagnostics/metrics` (4-layer telemetry via [`subscribe_four_layer_metrics`])
/// - `robot/<robot_id>/lowstate`, `robot/<robot_id>/fsm`, and `robot/<robot_id>/bms`
///   feeding [`VendorLowStateSnapshot::apply_vendor_json`].
pub struct LiveRobotTelemetryWorker {
    robot_id: String,
    endpoint: String,
    stop: Arc<AtomicBool>,
    rx: Receiver<LiveTelemetryEvent>,
    handle: Option<JoinHandle<()>>,
}

impl LiveRobotTelemetryWorker {
    pub fn start(robot_id: String, router_endpoint: String) -> Result<Self, String> {
        let rid = robot_id.trim().to_string();
        // Validate robot_id against Zenoh wildcard/selector injection.
        let _ = metrics_key(&rid)?;
        let ep_raw = router_endpoint.trim();
        let endpoint = if ep_raw.is_empty() {
            String::new()
        } else {
            normalize_zenoh_endpoint(ep_raw, 7447)?
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let (tx, rx) = mpsc::channel();
        let rid_bg = rid.clone();
        let ep_bg = endpoint.clone();
        let handle = thread::Builder::new()
            .name("robot-live-telemetry".into())
            .spawn(move || run_live_telemetry_loop(rid_bg, ep_bg, stop_bg, tx))
            .map_err(|e| format!("spawn live telemetry worker: {e}"))?;
        Ok(Self {
            robot_id: rid,
            endpoint,
            stop,
            rx,
            handle: Some(handle),
        })
    }

    pub fn poll(&self) -> Vec<LiveTelemetryEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    pub fn target(&self) -> (&str, &str) {
        (&self.robot_id, &self.endpoint)
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LiveRobotTelemetryWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

fn declare_vendor_subscriber(
    session: &zenoh::Session,
    topic: &str,
    default_schema: &'static str,
    snap: Arc<Mutex<VendorLowStateSnapshot>>,
    dirty: Arc<AtomicBool>,
) -> Result<zenoh::pubsub::Subscriber<()>, String> {
    session
        .declare_subscriber(topic.to_string())
        .callback(move |sample| {
            let bytes = sample.payload().to_bytes();
            let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
                return;
            };
            let schema = val
                .get("schema")
                .and_then(Value::as_str)
                .unwrap_or(default_schema);
            if let Ok(mut g) = snap.lock() {
                g.apply_vendor_json(schema, &val);
                dirty.store(true, Ordering::Release);
            }
        })
        .wait()
        .map_err(|e| format!("subscribe {topic}: {e}"))
}

fn run_live_telemetry_loop(
    robot_id: String,
    endpoint: String,
    stop: Arc<AtomicBool>,
    tx: Sender<LiveTelemetryEvent>,
) {
    let mut cfg = zenoh::Config::default();
    if !endpoint.is_empty() {
        if let Err(e) = cfg.insert_json5("connect/endpoints", &format!("[\"{endpoint}\"]")) {
            let _ = tx.send(LiveTelemetryEvent::Error(format!(
                "zenoh endpoint config: {e}"
            )));
            return;
        }
    }
    let session = match zenoh::open(cfg).wait() {
        Ok(s) => s,
        Err(e) => {
            let _ = tx.send(LiveTelemetryEvent::Error(format!("zenoh open: {e}")));
            return;
        }
    };
    let metrics_sub = match subscribe_four_layer_metrics(&session, &robot_id) {
        Ok(sub) => sub,
        Err(e) => {
            let _ = tx.send(LiveTelemetryEvent::Error(e));
            let _ = session.close().wait();
            return;
        }
    };

    let vendor_snap = Arc::new(Mutex::new(VendorLowStateSnapshot::default()));
    let vendor_dirty = Arc::new(AtomicBool::new(false));
    let lowstate_sub = match declare_vendor_subscriber(
        &session,
        &format!("robot/{robot_id}/lowstate"),
        "vendor.unitree.g1.lowstate.v1",
        Arc::clone(&vendor_snap),
        Arc::clone(&vendor_dirty),
    ) {
        Ok(s) => s,
        Err(e) => {
            let _ = tx.send(LiveTelemetryEvent::Error(e));
            drop(metrics_sub);
            let _ = session.close().wait();
            return;
        }
    };
    let fsm_sub = declare_vendor_subscriber(
        &session,
        &format!("robot/{robot_id}/fsm"),
        "vendor.unitree.g1.fsm.v1",
        Arc::clone(&vendor_snap),
        Arc::clone(&vendor_dirty),
    )
    .ok();
    let bms_sub = declare_vendor_subscriber(
        &session,
        &format!("robot/{robot_id}/bms"),
        "vendor.unitree.g1.bms.v1",
        Arc::clone(&vendor_snap),
        Arc::clone(&vendor_dirty),
    )
    .ok();

    let _ = tx.send(LiveTelemetryEvent::Connected {
        robot_id,
        endpoint,
    });

    while !stop.load(Ordering::Acquire) {
        for sample in metrics_sub.drain() {
            let _ = tx.send(LiveTelemetryEvent::FourLayer(sample));
        }
        if vendor_dirty.swap(false, Ordering::AcqRel) {
            if let Ok(g) = vendor_snap.lock() {
                let _ = tx.send(LiveTelemetryEvent::LowState(g.clone()));
            }
        }
        thread::sleep(Duration::from_millis(50));
    }

    drop(bms_sub);
    drop(fsm_sub);
    drop(lowstate_sub);
    drop(metrics_sub);
    let _ = session.close().wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zenoh_presence_parser_rejects_duplicate_boot_id_fail_closed() {
        let a = parse_presence_payload(
            br#"{"robot_id":"g1-01","model":"unitree_g1_23dof_dex1_real","boot_id":"boot-a","arp_ws_url":"ws://10.0.0.1:8765","zenoh_endpoint":"tcp/10.0.0.1:7447","mac_address":"AA:BB:CC:DD:EE:01"}"#,
        )
        .unwrap();
        // Exact duplicate heartbeat collapses cleanly to 1 entry.
        let dedup = reconcile_presence_announcements(vec![a.clone(), a.clone()]).unwrap();
        assert_eq!(dedup.len(), 1);

        // Same robot_id with different boot_id -> fail-closed DuplicateRobotsError.
        let b = DiscoveredRobotPresence {
            boot_id: "boot-b".into(),
            arp_ws_url: "ws://10.0.0.2:8765".into(),
            ..a
        };
        let err = reconcile_presence_announcements(vec![dedup[0].clone(), b]).unwrap_err();
        assert_eq!(err.robot_id, "g1-01");
        assert_eq!(err.endpoints.len(), 2);
    }

    #[test]
    fn live_telemetry_worker_receives_four_layer_metrics_and_vendor_lowstate_over_zenoh() {
        // Reserve an ephemeral loopback port for deterministic, firewall-proof Zenoh peer tests.
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let endpoint = format!("tcp/127.0.0.1:{port}");

        let mut pub_cfg = zenoh::Config::default();
        pub_cfg
            .insert_json5("listen/endpoints", &format!("[\"{endpoint}\"]"))
            .unwrap();
        pub_cfg.insert_json5("scouting/multicast/enabled", "false").unwrap();
        let pub_session = zenoh::open(pub_cfg).wait().unwrap();

        let mut worker =
            LiveRobotTelemetryWorker::start("g1-test-01".into(), endpoint).unwrap();

        let metrics_json = serde_json::json!({
            "ts_s": 123.5,
            "device_id": "g1-test-01",
            "host": "g1-host",
            "layers": {
                "hardware": {
                    "board": "Ascend310B1",
                    "cpu_load1": 1.25,
                    "mem_used_mb": 1024.0,
                    "mem_total_mb": 4096.0,
                    "npu": { "available": true, "temp_c": 46.5, "aicore_pct": 33.0 }
                },
                "middleware": { "dora_version": "1.1.0", "nodes_alive": 4 },
                "driver": { "arp_sdk_version": "0.2.0", "robot_state": "READY" },
                "task": { "active_channel": "dviz/g1-test-01/f072/*", "live_state": "streaming" }
            }
        });
        let lowstate_json = serde_json::json!({
            "schema": "vendor.unitree.g1.lowstate.v1",
            "q": [0.1, 0.2, 0.3],
            "fsm_id": 200,
            "fsm_name": "Ready",
            "bms": { "soc_pct": 87.0, "voltage_v": 51.2 }
        });

        let mut got_connected = false;
        let mut got_4layer = None;
        let mut got_lowstate = None;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline
            && (got_4layer.is_none() || got_lowstate.is_none())
        {
            let _ = pub_session
                .put(
                    "robot/g1-test-01/diagnostics/metrics",
                    serde_json::to_vec(&metrics_json).unwrap(),
                )
                .wait();
            let _ = pub_session
                .put(
                    "robot/g1-test-01/lowstate",
                    serde_json::to_vec(&lowstate_json).unwrap(),
                )
                .wait();
            for ev in worker.poll() {
                match ev {
                    LiveTelemetryEvent::Connected { .. } => got_connected = true,
                    LiveTelemetryEvent::FourLayer(m) => got_4layer = Some(m),
                    LiveTelemetryEvent::LowState(ls) => got_lowstate = Some(ls),
                    LiveTelemetryEvent::Error(e) => panic!("unexpected telemetry error: {e}"),
                }
            }
            thread::sleep(Duration::from_millis(80));
        }

        worker.stop();
        let _ = pub_session.close().wait();

        assert!(got_connected, "expected Connected event");
        let m = got_4layer.expect("expected FourLayerMetrics sample");
        assert_eq!(m.device_id, "g1-test-01");
        assert_eq!(m.layers.middleware.nodes_alive, 4);
        assert_eq!(m.layers.hardware.npu.temp_c, Some(46.5));
        let ls = got_lowstate.expect("expected VendorLowStateSnapshot sample");
        assert_eq!(ls.q, vec![0.1, 0.2, 0.3]);
        assert_eq!(ls.fsm_id, Some(200));
        assert_eq!(ls.fsm_name.as_deref(), Some("Ready"));
        assert_eq!(ls.bms_soc_pct, Some(87.0));
        assert_eq!(ls.bms_voltage_v, Some(51.2));
    }
}
