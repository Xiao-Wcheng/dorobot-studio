//! Pure-Rust MJCF (`.xml`) parser normalizing `<mujoco>` descriptions into `urdf_rs::Robot`
//! XML so `makepad_urdf_player::robot::load_robot_from_string` renders previews with zero new
//! crate dependencies (`roxmltree` + `urdf-rs` are already in `dorobot-studio-core`).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

const MAX_XML_BYTES: usize = 4 * 1024 * 1024;
const MAX_XML_NODES: usize = 50_000;
const MAX_XML_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RobotModelFormat {
    #[default]
    Urdf,
    Mjcf,
}

#[derive(Clone, Debug)]
pub struct MjcfSummary {
    pub robot_name: String,
    pub root_link: String,
    pub links: Vec<String>,
    pub joints: Vec<Value>,
    pub sensors: Vec<Value>,
    pub urdf_xml: String,
}

#[derive(Clone, Debug, Default)]
struct MjcfDefaults {
    geom_class: Option<String>,
    geom_rgba: Option<[f64; 4]>,
    geom_size: Option<Vec<f64>>,
    geom_type: Option<String>,
    joint_axis: Option<[f64; 3]>,
    joint_range: Option<[f64; 2]>,
    joint_limited: Option<bool>,
}

#[derive(Clone, Debug)]
struct MjcfMeshAsset {
    file: String,
    scale: [f64; 3],
}

fn parse_floats(raw: &str, attr: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in raw.split_whitespace() {
        let v: f64 = tok
            .parse()
            .map_err(|_| format!("Invalid float in {attr}: {tok}"))?;
        if !v.is_finite() {
            return Err(format!("Non-finite float in {attr}: {tok}"));
        }
        out.push(v);
    }
    Ok(out)
}

fn parse_vec3(raw: Option<&str>, default: [f64; 3], attr: &str) -> Result<[f64; 3], String> {
    let Some(s) = raw else { return Ok(default) };
    let v = parse_floats(s, attr)?;
    if v.len() == 3 {
        Ok([v[0], v[1], v[2]])
    } else if v.len() == 1 {
        Ok([v[0], v[0], v[0]])
    } else {
        Err(format!("Expected 3 floats for {attr}, got {}", v.len()))
    }
}

fn parse_vec4(raw: Option<&str>, attr: &str) -> Result<Option<[f64; 4]>, String> {
    let Some(s) = raw else { return Ok(None) };
    let v = parse_floats(s, attr)?;
    if v.len() == 4 {
        Ok(Some([v[0], v[1], v[2], v[3]]))
    } else {
        Err(format!("Expected 4 floats for {attr}, got {}", v.len()))
    }
}

/// Convert 3x3 rotation matrix (row-major) into URDF intrinsic XYZ (`roll, pitch, yaw`) radians.
fn mat3_to_rpy(r: [[f64; 3]; 3]) -> [f64; 3] {
    let sy = (-r[2][0]).clamp(-1.0, 1.0);
    let pitch = sy.asin();
    let cos_p = pitch.cos();
    let (roll, yaw) = if cos_p.abs() > 1e-6 {
        (r[2][1].atan2(r[2][2]), r[1][0].atan2(r[0][0]))
    } else {
        ((-r[1][2]).atan2(r[1][1]), 0.0)
    };
    [roll, pitch, yaw]
}

fn quat_wxyz_to_rpy(q: [f64; 4]) -> [f64; 3] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    mat3_to_rpy([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])
}

fn axisangle_to_rpy(axis: [f64; 3], angle_rad: f64) -> [f64; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if n < 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let (x, y, z) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let half = angle_rad * 0.5;
    let s = half.sin();
    quat_wxyz_to_rpy([half.cos(), x * s, y * s, z * s])
}

fn xyaxes_to_rpy(vals: &[f64]) -> Result<[f64; 3], String> {
    if vals.len() != 6 {
        return Err("MJCF xyaxes expects 6 floats".into());
    }
    let norm = |a: [f64; 3]| -> [f64; 3] {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        if l < 1e-12 { [1.0, 0.0, 0.0] } else { [a[0] / l, a[1] / l, a[2] / l] }
    };
    let x = norm([vals[0], vals[1], vals[2]]);
    let y0 = norm([vals[3], vals[4], vals[5]]);
    let z = norm([
        x[1] * y0[2] - x[2] * y0[1],
        x[2] * y0[0] - x[0] * y0[2],
        x[0] * y0[1] - x[1] * y0[0],
    ]);
    let y = norm([
        z[1] * x[2] - z[2] * x[1],
        z[2] * x[0] - z[0] * x[2],
        z[0] * x[1] - z[1] * x[0],
    ]);
    Ok(mat3_to_rpy([
        [x[0], y[0], z[0]],
        [x[1], y[1], z[1]],
        [x[2], y[2], z[2]],
    ]))
}

fn parse_rpy(node: roxmltree::Node<'_, '_>, angle_is_deg: bool) -> Result<[f64; 3], String> {
    let scale = if angle_is_deg { PI / 180.0 } else { 1.0 };
    if let Some(q) = parse_vec4(node.attribute("quat"), "quat")? {
        return Ok(quat_wxyz_to_rpy(q));
    }
    if let Some(e) = node.attribute("euler") {
        let v = parse_vec3(Some(e), [0.0; 3], "euler")?;
        return Ok([v[0] * scale, v[1] * scale, v[2] * scale]);
    }
    if let Some(aa) = node.attribute("axisangle") {
        let v = parse_floats(aa, "axisangle")?;
        if v.len() != 4 {
            return Err("MJCF axisangle expects 4 floats".into());
        }
        return Ok(axisangle_to_rpy([v[0], v[1], v[2]], v[3] * scale));
    }
    if let Some(xy) = node.attribute("xyaxes") {
        return xyaxes_to_rpy(&parse_floats(xy, "xyaxes")?);
    }
    Ok([0.0, 0.0, 0.0])
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn fmt3(v: [f64; 3]) -> String {
    format!("{:.6} {:.6} {:.6}", v[0], v[1], v[2])
}

fn validate_mjcf_security(xml_text: &str) -> Result<roxmltree::Document<'_>, String> {
    if xml_text.len() > MAX_XML_BYTES {
        return Err("MJCF XML exceeds 4 MiB limit".into());
    }
    if xml_text.contains("<!DOCTYPE") || xml_text.contains("<!ENTITY") {
        return Err("DTD/ENTITY declarations are forbidden in MJCF XML".into());
    }
    let doc = roxmltree::Document::parse(xml_text).map_err(|e| format!("MJCF XML parse: {e}"))?;
    if doc.descendants().count() > MAX_XML_NODES {
        return Err("MJCF XML node limit (50,000) exceeded".into());
    }
    for n in doc.descendants().filter(|n| n.is_element()) {
        if n.ancestors().count() > MAX_XML_DEPTH {
            return Err("MJCF XML nesting exceeds 64".into());
        }
    }
    if doc.root_element().tag_name().name() != "mujoco" {
        return Err("Root XML element must be <mujoco>".into());
    }
    Ok(doc)
}

fn safe_mesh_relpath(raw_file: &str, meshdir: &str, xml_dir: &Path, package_root: &Path) -> Result<String, String> {
    if raw_file.contains("..") || raw_file.contains('\\') || raw_file.starts_with('/') {
        return Err(format!("Unsafe mesh path rejected: {raw_file}"));
    }
    let candidate = if !meshdir.is_empty() {
        xml_dir.join(meshdir).join(raw_file)
    } else {
        xml_dir.join(raw_file)
    };
    let meta = std::fs::symlink_metadata(&candidate)
        .map_err(|e| format!("MJCF mesh missing ({raw_file}): {e}"))?;
    if meta.file_type().is_symlink() {
        return Err(format!("MJCF mesh symlink rejected: {raw_file}"));
    }
    let canon_root = package_root
        .canonicalize()
        .map_err(|e| format!("package root canonicalize: {e}"))?;
    let canon_file = candidate
        .canonicalize()
        .map_err(|e| format!("mesh canonicalize: {e}"))?;
    let rel = canon_file
        .strip_prefix(&canon_root)
        .map_err(|_| format!("MJCF mesh escapes package root: {raw_file}"))?;
    Ok(rel.to_string_lossy().replace('\\', "/"))
}

fn collect_defaults(
    node: roxmltree::Node<'_, '_>,
    inherited: &MjcfDefaults,
    map: &mut BTreeMap<String, MjcfDefaults>,
) -> Result<(), String> {
    let mut cur = inherited.clone();
    if let Some(c) = node.attribute("class") {
        cur.geom_class = Some(c.to_string());
    }
    for child in node.children().filter(|n| n.is_element()) {
        match child.tag_name().name() {
            "geom" => {
                if let Some(rgba) = parse_vec4(child.attribute("rgba"), "default.geom.rgba")? {
                    cur.geom_rgba = Some(rgba);
                }
                if let Some(sz) = child.attribute("size") {
                    cur.geom_size = Some(parse_floats(sz, "default.geom.size")?);
                }
                if let Some(t) = child.attribute("type") {
                    cur.geom_type = Some(t.to_string());
                }
            }
            "joint" => {
                if let Some(ax) = child.attribute("axis") {
                    cur.joint_axis = Some(parse_vec3(Some(ax), [0.0, 0.0, 1.0], "default.joint.axis")?);
                }
                if let Some(rg) = child.attribute("range") {
                    let v = parse_floats(rg, "default.joint.range")?;
                    if v.len() == 2 {
                        cur.joint_range = Some([v[0], v[1]]);
                    }
                }
                if let Some(lim) = child.attribute("limited") {
                    cur.joint_limited = Some(lim != "false");
                }
            }
            "default" => {
                collect_defaults(child, &cur, map)?;
            }
            _ => {}
        }
    }
    let key = node.attribute("class").unwrap_or("").to_string();
    map.insert(key, cur);
    Ok(())
}

/// Parse MJCF XML text into a normalized URDF XML string + metadata summary.
pub fn parse_mjcf_to_urdf(
    xml_text: &str,
    package_root: &Path,
    xml_dir: &Path,
) -> Result<MjcfSummary, String> {
    let doc = validate_mjcf_security(xml_text)?;
    let root = doc.root_element();
    let robot_name = root.attribute("model").unwrap_or("mjcf_robot").to_string();

    let mut angle_is_deg = true; // MuJoCo compiler default is degree
    let mut meshdir = String::new();
    let mut defaults_map: BTreeMap<String, MjcfDefaults> = BTreeMap::new();
    defaults_map.insert(String::new(), MjcfDefaults::default());
    let mut meshes: BTreeMap<String, MjcfMeshAsset> = BTreeMap::new();
    let mut materials: BTreeMap<String, [f64; 4]> = BTreeMap::new();
    let mut sensors: Vec<Value> = Vec::new();

    for child in root.children().filter(|n| n.is_element()) {
        match child.tag_name().name() {
            "compiler" => {
                if let Some(a) = child.attribute("angle") {
                    angle_is_deg = a.eq_ignore_ascii_case("degree");
                }
                if let Some(md) = child.attribute("meshdir") {
                    meshdir = md.trim().to_string();
                }
            }
            "default" => {
                let base = defaults_map.get("").cloned().unwrap_or_default();
                collect_defaults(child, &base, &mut defaults_map)?;
            }
            "asset" => {
                for a in child.children().filter(|n| n.is_element()) {
                    match a.tag_name().name() {
                        "mesh" => {
                            let Some(file) = a.attribute("file") else { continue };
                            let name = a
                                .attribute("name")
                                .map(String::from)
                                .unwrap_or_else(|| {
                                    Path::new(file)
                                        .file_stem()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or(file)
                                        .to_string()
                                });
                            let scale = parse_vec3(a.attribute("scale"), [1.0, 1.0, 1.0], "mesh.scale")?;
                            let rel = safe_mesh_relpath(file, &meshdir, xml_dir, package_root)?;
                            meshes.insert(name, MjcfMeshAsset { file: rel, scale });
                        }
                        "material" => {
                            if let (Some(name), Some(rgba)) = (
                                a.attribute("name"),
                                parse_vec4(a.attribute("rgba"), "material.rgba")?,
                            ) {
                                materials.insert(name.to_string(), rgba);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "sensor" => {
                for s in child.children().filter(|n| n.is_element()) {
                    let attrs: BTreeMap<_, _> = s.attributes().map(|a| (a.name(), a.value())).collect();
                    sensors.push(json!({"tag": s.tag_name().name(), "attributes": attrs}));
                }
            }
            _ => {}
        }
    }

    let worldbody = root
        .children()
        .find(|n| n.has_tag_name("worldbody"))
        .ok_or("MJCF missing <worldbody>")?;

    let mut links_out: Vec<String> = Vec::new();
    let mut link_xml = String::new();
    let mut joint_xml = String::new();
    let mut joints_meta: Vec<Value> = Vec::new();
    let mut body_seq = 0usize;

    links_out.push("world".into());
    link_xml.push_str("  <link name=\"world\"/>\n");

    #[allow(clippy::too_many_arguments)]
    fn visit_body(
        node: roxmltree::Node<'_, '_>,
        parent_name: &str,
        angle_is_deg: bool,
        defaults_map: &BTreeMap<String, MjcfDefaults>,
        meshes: &BTreeMap<String, MjcfMeshAsset>,
        materials: &BTreeMap<String, [f64; 4]>,
        links_out: &mut Vec<String>,
        link_xml: &mut String,
        joint_xml: &mut String,
        joints_meta: &mut Vec<Value>,
        body_seq: &mut usize,
    ) -> Result<(), String> {
        *body_seq += 1;
        let name = node
            .attribute("name")
            .map(String::from)
            .unwrap_or_else(|| format!("body_{}", *body_seq));
        let pos = parse_vec3(node.attribute("pos"), [0.0; 3], "body.pos")?;
        let rpy = parse_rpy(node, angle_is_deg)?;
        let child_class = node.attribute("childclass").unwrap_or("");
        let def = defaults_map
            .get(child_class)
            .or_else(|| defaults_map.get(""))
            .cloned()
            .unwrap_or_default();

        links_out.push(name.clone());
        link_xml.push_str(&format!("  <link name=\"{}\">\n", xml_escape(&name)));
        for geom in node.children().filter(|n| n.has_tag_name("geom")) {
            let g_def = geom
                .attribute("class")
                .and_then(|c| defaults_map.get(c))
                .unwrap_or(&def);
            let gtype = geom
                .attribute("type")
                .or(g_def.geom_type.as_deref())
                .unwrap_or("sphere");
            let gpos = parse_vec3(geom.attribute("pos"), [0.0; 3], "geom.pos")?;
            let grpy = parse_rpy(geom, angle_is_deg)?;
            let rgba = parse_vec4(geom.attribute("rgba"), "geom.rgba")?
                .or_else(|| geom.attribute("material").and_then(|m| materials.get(m).copied()))
                .or(g_def.geom_rgba)
                .unwrap_or([0.65, 0.70, 0.76, 1.0]);
            let sizes = match geom.attribute("size") {
                Some(s) => parse_floats(s, "geom.size")?,
                None => g_def.geom_size.clone().unwrap_or_default(),
            };
            let geom_tag = match gtype {
                "mesh" => {
                    let Some(mname) = geom.attribute("mesh") else { continue };
                    let Some(asset) = meshes.get(mname) else {
                        return Err(format!("Unknown MJCF mesh reference: {mname}"));
                    };
                    format!(
                        "<mesh filename=\"{}\" scale=\"{}\"/>",
                        xml_escape(&asset.file),
                        fmt3(asset.scale)
                    )
                }
                "box" => {
                    let hx = sizes.first().copied().unwrap_or(0.05);
                    let hy = sizes.get(1).copied().unwrap_or(hx);
                    let hz = sizes.get(2).copied().unwrap_or(hy);
                    format!("<box size=\"{}\"/>", fmt3([hx * 2.0, hy * 2.0, hz * 2.0]))
                }
                "cylinder" | "capsule" => {
                    let r = sizes.first().copied().unwrap_or(0.03);
                    let h = sizes.get(1).copied().unwrap_or(0.06);
                    format!("<cylinder radius=\"{r:.6}\" length=\"{:.6}\"/>", h * 2.0)
                }
                _ => {
                    let r = sizes.first().copied().unwrap_or(0.03);
                    format!("<sphere radius=\"{r:.6}\"/>")
                }
            };
            link_xml.push_str(&format!(
                "    <visual>\n      <origin xyz=\"{}\" rpy=\"{}\"/>\n      <geometry>{geom_tag}</geometry>\n      <material name=\"mat_{}\"><color rgba=\"{:.4} {:.4} {:.4} {:.4}\"/></material>\n    </visual>\n",
                fmt3(gpos),
                fmt3(grpy),
                xml_escape(&name),
                rgba[0], rgba[1], rgba[2], rgba[3]
            ));
        }
        link_xml.push_str("  </link>\n");

        // Primary joint connecting parent -> body (additional MJCF joints on same body are recorded in metadata)
        let body_joints: Vec<_> = node.children().filter(|n| n.has_tag_name("joint")).collect();
        if let Some(jnode) = body_joints.first() {
            let j_def = jnode
                .attribute("class")
                .and_then(|c| defaults_map.get(c))
                .unwrap_or(&def);
            let jname = jnode
                .attribute("name")
                .map(String::from)
                .unwrap_or_else(|| format!("joint_{name}"));
            let jtype_raw = jnode.attribute("type").unwrap_or("hinge");
            let limited = jnode
                .attribute("limited")
                .map(|v| v != "false")
                .or(j_def.joint_limited)
                .unwrap_or(false);
            let axis = parse_vec3(
                jnode.attribute("axis"),
                j_def.joint_axis.unwrap_or([0.0, 0.0, 1.0]),
                "joint.axis",
            )?;
            let range = match jnode.attribute("range") {
                Some(r) => {
                    let v = parse_floats(r, "joint.range")?;
                    if v.len() == 2 {
                        let mult = if jtype_raw == "hinge" && angle_is_deg {
                            PI / 180.0
                        } else {
                            1.0
                        };
                        Some([v[0] * mult, v[1] * mult])
                    } else {
                        None
                    }
                }
                None => j_def.joint_range.map(|rg| {
                    if jtype_raw == "hinge" && angle_is_deg {
                        [rg[0] * PI / 180.0, rg[1] * PI / 180.0]
                    } else {
                        rg
                    }
                }),
            };
            let urdf_type = match jtype_raw {
                "hinge" => {
                    if limited || range.is_some() {
                        "revolute"
                    } else {
                        "continuous"
                    }
                }
                "slide" => "prismatic",
                _ => "fixed",
            };
            let [lo, hi] = range.unwrap_or([-PI, PI]);
            joint_xml.push_str(&format!(
                "  <joint name=\"{}\" type=\"{urdf_type}\">\n    <parent link=\"{}\"/>\n    <child link=\"{}\"/>\n    <origin xyz=\"{}\" rpy=\"{}\"/>\n    <axis xyz=\"{}\"/>\n    <limit lower=\"{lo:.6}\" upper=\"{hi:.6}\" effort=\"100\" velocity=\"10\"/>\n  </joint>\n",
                xml_escape(&jname),
                xml_escape(parent_name),
                xml_escape(&name),
                fmt3(pos),
                fmt3(rpy),
                fmt3(axis),
            ));
            joints_meta.push(json!({
                "name": jname,
                "type": jtype_raw,
                "parent": parent_name,
                "child": name,
                "axis": axis,
                "range": range,
            }));
        } else {
            joint_xml.push_str(&format!(
                "  <joint name=\"fixed_{}\" type=\"fixed\">\n    <parent link=\"{}\"/>\n    <child link=\"{}\"/>\n    <origin xyz=\"{}\" rpy=\"{}\"/>\n  </joint>\n",
                xml_escape(&name),
                xml_escape(parent_name),
                xml_escape(&name),
                fmt3(pos),
                fmt3(rpy),
            ));
        }

        for sub in node.children().filter(|n| n.has_tag_name("body")) {
            visit_body(
                sub,
                &name,
                angle_is_deg,
                defaults_map,
                meshes,
                materials,
                links_out,
                link_xml,
                joint_xml,
                joints_meta,
                body_seq,
            )?;
        }
        Ok(())
    }

    for body in worldbody.children().filter(|n| n.has_tag_name("body")) {
        visit_body(
            body,
            "world",
            angle_is_deg,
            &defaults_map,
            &meshes,
            &materials,
            &mut links_out,
            &mut link_xml,
            &mut joint_xml,
            &mut joints_meta,
            &mut body_seq,
        )?;
    }

    let urdf_xml = format!(
        "<?xml version=\"1.0\"?>\n<robot name=\"{}\">\n{link_xml}{joint_xml}</robot>\n",
        xml_escape(&robot_name)
    );
    // Validate normalized URDF syntax immediately using urdf-rs.
    urdf_rs::read_from_string(&urdf_xml).map_err(|e| format!("MJCF->URDF validation: {e}"))?;

    Ok(MjcfSummary {
        robot_name,
        root_link: "world".into(),
        links: links_out,
        joints: joints_meta,
        sensors,
        urdf_xml,
    })
}

/// Convert an MJCF `.xml` file on disk into a previewable `makepad_urdf_player::robot::Robot`.
pub fn load_mjcf_preview(
    xml_path: &Path,
    package_root: &Path,
) -> Result<makepad_urdf_player::robot::Robot, String> {
    let text = std::fs::read_to_string(xml_path)
        .map_err(|e| format!("read MJCF {}: {e}", xml_path.display()))?;
    let xml_dir = xml_path.parent().unwrap_or(package_root);
    let summary = parse_mjcf_to_urdf(&text, package_root, xml_dir)?;
    let canon = package_root
        .canonicalize()
        .map_err(|e| format!("package_root: {e}"))?;
    let base = canon.to_string_lossy();
    let base = base
        .strip_prefix(r"\\?\")
        .unwrap_or(&base)
        .replace('\\', "/");
    makepad_urdf_player::robot::load_robot_from_string(&summary.urdf_xml, &base)
        .map_err(|e| format!("load MJCF preview: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mjcf_xml_loads_into_robot_preview_and_rejects_xxe() {
        let dir = tempfile::tempdir().unwrap();
        let mjcf = r#"
        <mujoco model="demo_two_link">
          <compiler angle="degree"/>
          <default>
            <geom rgba="0.2 0.6 0.9 1.0"/>
          </default>
          <worldbody>
            <body name="base_link" pos="0 0 0.5">
              <geom type="box" size="0.15 0.15 0.05"/>
              <body name="arm_1" pos="0 0 0.1">
                <joint name="j1_hinge" type="hinge" axis="0 0 1" range="-90 90"/>
                <geom type="cylinder" size="0.03 0.2" pos="0 0 0.2"/>
                <body name="slider" pos="0 0 0.4">
                  <joint name="j2_slide" type="slide" axis="0 0 1" range="0 0.2"/>
                  <geom type="sphere" size="0.04"/>
                </body>
              </body>
            </body>
          </worldbody>
        </mujoco>
        "#;
        let path = dir.path().join("demo.xml");
        std::fs::write(&path, mjcf).unwrap();

        let robot = load_mjcf_preview(&path, dir.path()).unwrap();
        assert_eq!(robot.name, "demo_two_link");
        assert!(robot.num_links() >= 4);
        assert!(robot.num_movable_joints() >= 2);
        assert!(robot.joints.iter().any(|j| j.name == "j1_hinge"));
        assert!(robot.joints.iter().any(|j| j.name == "j2_slide"));

        let evil = r#"<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><mujoco/>"#;
        assert!(parse_mjcf_to_urdf(evil, dir.path(), dir.path()).is_err());
    }
}
