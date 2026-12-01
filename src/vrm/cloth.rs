// SPDX-License-Identifier: GPL-3.0-or-later
// Cloth that sways: a skirt or a long coat is the part of the body that hangs away from the legs. A ring of chains of bones hangs from the
// hips (spring bones, so a game or a tracking app swings them), the points of the body that are away from the legs follow those chains, and
// the points next to the legs keep following the legs. Balls on the legs keep the cloth from going through them.

use super::model::{Bone, Collider, Model3d, Spring};

const CHAINS: usize = 12;
const LINKS: usize = 3;

fn dist_to_segment(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len2 = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).max(1e-9);
    let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / len2).clamp(0.0, 1.0);
    let q = [a[0] + ab[0] * t - p[0], a[1] + ab[1] * t - p[1], a[2] + ab[2] * t - p[2]];
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt()
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Add the swinging cloth. False when the character has no cloth hanging away from its legs (trousers, bare legs).
pub fn add_cloth(model: &mut Model3d) -> bool {
    let (Some(hips), Some(lul), Some(rul), Some(lll), Some(rll), Some(lf), Some(rf)) = (
        model.bone("hips"),
        model.bone("leftUpperLeg"),
        model.bone("rightUpperLeg"),
        model.bone("leftLowerLeg"),
        model.bone("rightLowerLeg"),
        model.bone("leftFoot"),
        model.bone("rightFoot"),
    ) else {
        return false;
    };
    let Some(body) = model.parts.iter().position(|p| p.name == "Body") else { return false };
    let bone_pos: Vec<[f32; 3]> = model.bones.iter().map(|b| b.pos).collect();
    let pos = |i: usize| bone_pos[i];
    let (hp, ankle_y) = (pos(hips), (pos(lf)[1] + pos(rf)[1]) * 0.5);
    let legs: [[[f32; 3]; 3]; 2] = [[pos(lul), pos(lll), pos(lf)], [pos(rul), pos(rll), pos(rf)]];
    let leg_dist = |p: [f32; 3]| legs.iter().map(|l| dist_to_segment(p, l[0], l[1]).min(dist_to_segment(p, l[1], l[2]))).fold(f32::MAX, f32::min);
    let verts = model.parts[body].verts.clone();
    // how thick a leg is here: the middle distance of the points of the lower leg (below the knee)
    let knee_y = (pos(lll)[1] + pos(rll)[1]) * 0.5;
    let mut lower: Vec<f32> = verts.iter().filter(|v| v[1] < knee_y && v[1] > ankle_y + 0.04).map(|v| leg_dist(*v)).collect();
    lower.sort_by(|a, b| a.total_cmp(b));
    let leg_r = if lower.len() > 50 { lower[lower.len() / 2] * 1.4 + 0.01 } else { 0.07 };
    // the cloth: below the hips, and away from the legs
    let fall = |v: &[f32; 3]| ((hp[1] - v[1]) / 0.08).clamp(0.0, 1.0);
    let cloth_w: Vec<f32> = verts.iter().map(|v| if v[1] > hp[1] - 0.01 || v[1] < ankle_y + 0.03 { 0.0 } else { smooth(leg_r * 1.1, leg_r * 2.2, leg_dist(*v)) * fall(v) }).collect();
    let count = cloth_w.iter().filter(|w| **w > 0.5).count();
    if count < 120 {
        return false;
    }
    // the size of the skirt: how far its points reach from the middle (the hips), and how low it hangs
    let mut reach: Vec<f32> = Vec::new();
    let mut low = hp[1];
    for (v, w) in verts.iter().zip(&cloth_w) {
        if *w > 0.5 {
            reach.push(((v[0] - hp[0]).powi(2) + (v[2] - hp[2]).powi(2)).sqrt());
            low = low.min(v[1]);
        }
    }
    reach.sort_by(|a, b| a.total_cmp(b));
    let hem_r = reach[reach.len() * 9 / 10].max(0.12);
    let top_r = (hem_r * 0.45).max(0.08);
    let drop = (hp[1] - low).max(0.12);
    // the chains: a ring around the hips, every chain hangs down and flares out
    let mut joints3: Vec<Vec<[f32; 3]>> = Vec::new();
    for c in 0..CHAINS {
        let a = c as f32 / CHAINS as f32 * std::f32::consts::TAU;
        let (dx, dz) = (a.cos(), a.sin());
        let js: Vec<[f32; 3]> = (0..=LINKS)
            .map(|k| {
                let f = k as f32 / LINKS as f32;
                let r = top_r + (hem_r - top_r) * f;
                [hp[0] + dx * r, hp[1] - 0.02 - (drop - 0.02) * f, hp[2] + dz * r]
            })
            .collect();
        joints3.push(js);
    }
    // the bones: the first joint of a chain is the top (on the hips), the others are bones that swing
    let mut bone_of: Vec<Vec<usize>> = Vec::new();
    for (ci, js) in joints3.iter().enumerate() {
        let mut parent = hips;
        let mut idx = Vec::new();
        for k in 1..js.len() {
            let tip = if k + 1 < js.len() { js[k + 1] } else { [js[k][0] + (js[k][0] - js[k - 1][0]) * 0.5, js[k][1] + (js[k][1] - js[k - 1][1]) * 0.5, js[k][2] + (js[k][2] - js[k - 1][2]) * 0.5] };
            model.bones.push(Bone { name: format!("cloth{ci}_{k}"), humanoid: false, parent: Some(parent), pos: js[k], tip });
            parent = model.bones.len() - 1;
            idx.push(parent);
        }
        model.springs.push(Spring { name: format!("cloth{ci}"), joints: idx.clone(), hit_radius: 0.02, stiffness: 0.45, gravity: 0.12, drag: 0.4 });
        bone_of.push(idx);
    }
    // balls on the legs so the cloth does not go through them
    for (u, l) in [(lul, lll), (rul, rll)] {
        let (a, b) = (pos(u), pos(l));
        model.colliders.push(Collider { bone: u, offset: [0.0, 0.0, 0.0], radius: leg_r * 0.9 });
        model.colliders.push(Collider { bone: u, offset: [(b[0] - a[0]) * 0.5, (b[1] - a[1]) * 0.5, (b[2] - a[2]) * 0.5], radius: leg_r * 0.8 });
    }
    // the weights: the cloth share of a point goes to the two nearest chains (and the two bones along them), the rest stays as it was
    let part = &mut model.parts[body];
    for i in 0..part.verts.len() {
        let w = cloth_w[i];
        if w < 0.02 {
            continue;
        }
        let p = part.verts[i];
        let mut near: Vec<(usize, f32, f32)> = joints3.iter().enumerate().map(|(ci, js)| { let (d, at) = super::hair::along_chain(p, js); (ci, d, at) }).collect();
        near.sort_by(|a, b| a.1.total_cmp(&b.1));
        near.truncate(2);
        let total: f32 = near.iter().map(|n| 1.0 / (n.1 * n.1 + 1e-4)).sum();
        let mut acc: Vec<(usize, f32)> = (0..4).filter(|k| part.weights[i][*k] > 0.0).map(|k| (part.joints[i][k] as usize, part.weights[i][k] * (1.0 - w))).collect();
        for (ci, d, at) in near {
            let share = 1.0 / (d * d + 1e-4) / total * w;
            let last = bone_of[ci].len();
            let seg = (at.floor() as usize).min(last.saturating_sub(1));
            let t = (at - seg as f32).clamp(0.0, 1.0);
            let upper = if seg == 0 { hips } else { bone_of[ci][seg - 1] };
            let lower = bone_of[ci][seg.min(last - 1)];
            for (b, wt) in [(upper, 1.0 - t), (lower, t)] {
                match acc.iter_mut().find(|a| a.0 == b) {
                    Some(a) => a.1 += wt * share,
                    None => acc.push((b, wt * share)),
                }
            }
        }
        acc.sort_by(|a, b| b.1.total_cmp(&a.1));
        acc.truncate(4);
        let sum: f32 = acc.iter().map(|a| a.1).sum::<f32>().max(1e-9);
        let (mut j, mut ww) = ([0u16; 4], [0.0f32; 4]);
        for (k, (b, x)) in acc.iter().enumerate() {
            j[k] = *b as u16;
            ww[k] = x / sum;
        }
        part.joints[i] = j;
        part.weights[i] = ww;
    }
    true
}
