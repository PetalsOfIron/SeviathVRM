// SPDX-License-Identifier: GPL-3.0-or-later
// A VRM file (1.0) read into the model the preview draws: the bones with their humanoid names, and the meshes grouped by material (the hair
// of a VRoid model is hundreds of small meshes with two materials), every group with its picture and its skin weights. The expressions
// and the springs are not read: the file itself is what is saved, this is only to look at it.

use std::collections::HashMap;

use image::RgbaImage;

use super::gltf::read_glb;
use super::model::{Bone, Model3d, Part3d};

type Mat = [f32; 16];

fn mul(a: &Mat, b: &Mat) -> Mat {
    let mut r = [0.0f32; 16];
    for c in 0..4 {
        for row in 0..4 {
            r[c * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[c * 4 + k]).sum();
        }
    }
    r
}

fn local(n: &serde_json::Value) -> Mat {
    if let Some(m) = n["matrix"].as_array() {
        let mut r = [0.0f32; 16];
        for (i, v) in m.iter().take(16).enumerate() {
            r[i] = v.as_f64().unwrap_or(0.0) as f32;
        }
        return r;
    }
    let f = |k: &str, d: &[f32]| -> Vec<f32> { n[k].as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_else(|| d.to_vec()) };
    let (t, q, s) = (f("translation", &[0.0; 3]), f("rotation", &[0.0, 0.0, 0.0, 1.0]), f("scale", &[1.0; 3]));
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let mut m = [
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w), 0.0,
        2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w), 0.0,
        2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y), 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    for c in 0..3 {
        for row in 0..3 {
            m[c * 4 + row] *= s[c];
        }
    }
    m[12] = t[0];
    m[13] = t[1];
    m[14] = t[2];
    m
}

fn world_of(i: usize, nodes: &[serde_json::Value], parent: &[Option<usize>], cache: &mut Vec<Option<Mat>>) -> Mat {
    if let Some(m) = cache[i] {
        return m;
    }
    let l = local(&nodes[i]);
    let m = match parent[i] {
        Some(p) => mul(&world_of(p, nodes, parent, cache), &l),
        None => l,
    };
    cache[i] = Some(m);
    m
}

pub fn load(bytes: &[u8]) -> Result<Model3d, String> {
    let g = read_glb(bytes)?;
    let nodes = g.json["nodes"].as_array().ok_or("The file has no nodes.")?;
    let mut parent: Vec<Option<usize>> = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in n["children"].as_array().into_iter().flatten() {
            if let Some(c) = c.as_u64() {
                if let Some(slot) = parent.get_mut(c as usize) {
                    *slot = Some(i);
                }
            }
        }
    }
    let mut world: Vec<Option<Mat>> = vec![None; nodes.len()];
    // the humanoid names of the nodes
    let mut human: HashMap<usize, String> = HashMap::new();
    if let Some(hb) = g.json["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].as_object() {
        for (name, v) in hb {
            if let Some(n) = v["node"].as_u64() {
                human.insert(n as usize, name.clone());
            }
        }
    }
    // VRM 0.x lists them: [{ "bone": "hips", "node": 1 }, ...]
    if let Some(hb) = g.json["extensions"]["VRM"]["humanoid"]["humanBones"].as_array() {
        for v in hb {
            if let (Some(name), Some(n)) = (v["bone"].as_str(), v["node"].as_u64()) {
                human.insert(n as usize, name.to_string());
            }
        }
    }
    // the bones: every node that a skin uses as a joint
    let mut bone_of: HashMap<usize, usize> = HashMap::new();
    let mut order: Vec<usize> = Vec::new();
    for sk in g.json["skins"].as_array().into_iter().flatten() {
        for j in sk["joints"].as_array().into_iter().flatten() {
            let n = j.as_u64().unwrap_or(0) as usize;
            if n < nodes.len() && !bone_of.contains_key(&n) {
                bone_of.insert(n, order.len());
                order.push(n);
            }
        }
    }
    let mut bones: Vec<Bone> = Vec::new();
    for &n in &order {
        let w = world_of(n, nodes, &parent, &mut world);
        let name = human.get(&n).cloned().unwrap_or_else(|| nodes[n]["name"].as_str().unwrap_or("bone").to_string());
        let mut p = parent[n];
        while let Some(pp) = p {
            if bone_of.contains_key(&pp) {
                break;
            }
            p = parent[pp];
        }
        bones.push(Bone { name, humanoid: human.contains_key(&n), parent: p.and_then(|pp| bone_of.get(&pp).copied()), pos: [w[12], w[13], w[14]], tip: [w[12], w[13], w[14]] });
    }
    // the pictures, at most 1024 pixels, read once
    let mut pictures: HashMap<usize, RgbaImage> = HashMap::new();
    let mut picture = |tex: usize| -> Option<RgbaImage> {
        if let Some(p) = pictures.get(&tex) {
            return Some(p.clone());
        }
        let src = g.json["textures"].get(tex)?["source"].as_u64()? as usize;
        let img = image::load_from_memory(g.image(src).ok()?).ok()?.to_rgba8();
        let img = if img.width() > 1024 { image::imageops::resize(&img, 1024, (img.height() * 1024 / img.width()).max(1), image::imageops::FilterType::Triangle) } else { img };
        pictures.insert(tex, img.clone());
        Some(img)
    };
    // the meshes, grouped by material
    let mut groups: HashMap<usize, Part3d> = HashMap::new();
    let mut group_order: Vec<usize> = Vec::new();
    for n in nodes.iter() {
        let (Some(mesh), Some(skin)) = (n["mesh"].as_u64(), n["skin"].as_u64()) else { continue };
        let joints_of: Vec<usize> = g.json["skins"][skin as usize]["joints"].as_array().map(|a| a.iter().map(|j| j.as_u64().unwrap_or(0) as usize).collect()).unwrap_or_default();
        let mesh = &g.json["meshes"][mesh as usize];
        for prim in mesh["primitives"].as_array().into_iter().flatten() {
            let at = &prim["attributes"];
            let (Some(pa), Some(ia)) = (at["POSITION"].as_u64(), prim["indices"].as_u64()) else { continue };
            let pos = g.vec3s(pa as usize)?;
            let normals = at["NORMAL"].as_u64().map(|a| g.vec3s(a as usize)).transpose()?.unwrap_or_else(|| vec![[0.0, 0.0, 1.0]; pos.len()]);
            let uvs = at["TEXCOORD_0"].as_u64().map(|a| g.vec2s(a as usize)).transpose()?.unwrap_or_else(|| vec![[0.0, 0.0]; pos.len()]);
            let (jraw, wraw) = match (at["JOINTS_0"].as_u64(), at["WEIGHTS_0"].as_u64()) {
                (Some(j), Some(w)) => (g.uints(j as usize)?, g.floats(w as usize)?),
                _ => (vec![0; pos.len() * 4], (0..pos.len()).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect()),
            };
            if normals.len() != pos.len() || uvs.len() != pos.len() || jraw.len() < pos.len() * 4 || wraw.len() < pos.len() * 4 {
                continue;
            }
            let idx = g.index_list(ia as usize)?;
            let mat = prim["material"].as_u64().unwrap_or(0) as usize;
            if !groups.contains_key(&mat) {
                let m = &g.json["materials"][mat];
                let tex = m["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64().map(|t| t as usize);
                let mut img = tex.and_then(&mut picture).unwrap_or_else(|| RgbaImage::from_pixel(2, 2, image::Rgba([200, 200, 200, 255])));
                if let Some(f) = m["pbrMetallicRoughness"]["baseColorFactor"].as_array() {
                    let f: Vec<f32> = f.iter().map(|v| v.as_f64().unwrap_or(1.0) as f32).collect();
                    if f.len() >= 3 && f[..3].iter().any(|c| (c - 1.0).abs() > 0.01) {
                        for p in img.pixels_mut() {
                            for k in 0..3 {
                                p.0[k] = (p.0[k] as f32 * f[k]).clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
                groups.insert(mat, Part3d { name: m["name"].as_str().unwrap_or("part").to_string(), layer: 0, verts: Vec::new(), normals: Vec::new(), uvs: Vec::new(), tris: Vec::new(), joints: Vec::new(), weights: Vec::new(), image: img, morphs: Vec::new() });
                group_order.push(mat);
            }
            let part = groups.get_mut(&mat).unwrap();
            let base = part.verts.len() as u32;
            for i in 0..pos.len() {
                part.verts.push(pos[i]);
                part.normals.push(normals[i]);
                part.uvs.push(uvs[i]);
                let mut j = [0u16; 4];
                let mut w = [0.0f32; 4];
                for k in 0..4 {
                    let node = joints_of.get(jraw[i * 4 + k] as usize).copied().unwrap_or(0);
                    j[k] = bone_of.get(&node).copied().unwrap_or(0) as u16;
                    w[k] = wraw[i * 4 + k];
                }
                part.joints.push(j);
                part.weights.push(w);
            }
            part.tris.extend(idx.chunks_exact(3).map(|t| [t[0] + base, t[1] + base, t[2] + base]));
        }
    }
    let parts: Vec<Part3d> = group_order.into_iter().filter_map(|m| groups.remove(&m)).collect();
    if parts.is_empty() || bones.is_empty() {
        return Err("The file has no skinned meshes.".into());
    }
    let name = g.json["extensions"]["VRMC_vrm"]["meta"]["name"].as_str().or(g.json["extensions"]["VRM"]["meta"]["title"].as_str()).unwrap_or("Character").to_string();
    Ok(Model3d { name, author: String::new(), parts, bones, expressions: Vec::new(), springs: Vec::new(), colliders: Vec::new(), scale: 1.0, landmarks: Vec::new(), hair_chains: Vec::new(), t_pose: false })
}
