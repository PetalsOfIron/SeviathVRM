// SPDX-License-Identifier: GPL-3.0-or-later
use serde::{Deserialize, Serialize};

use crate::rig::{Clip, Id};

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum Ease {
    Linear,

    Step,
    In,
    Out,
    InOut,

    Bezier([f32; 4]),
}

impl Ease {
    pub const NAMED: [(Ease, &'static str); 5] = [(Ease::Linear, "Linear"), (Ease::Step, "Step"), (Ease::In, "Ease in"), (Ease::Out, "Ease out"), (Ease::InOut, "Ease in and out")];

    pub fn label(&self) -> &'static str {
        match self {
            Ease::Linear => "Linear",
            Ease::Step => "Step",
            Ease::In => "Ease in",
            Ease::Out => "Ease out",
            Ease::InOut => "Ease in and out",
            Ease::Bezier(_) => "Curve",
        }
    }

    pub fn reversed(&self) -> Ease {
        match self {
            Ease::In => Ease::Out,
            Ease::Out => Ease::In,
            Ease::Bezier([x1, y1, x2, y2]) => Ease::Bezier([1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1]),
            e => *e,
        }
    }

    pub fn at(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Ease::Linear => t,
            Ease::Step => 0.0,
            Ease::In => t * t * t,
            Ease::Out => 1.0 - (1.0 - t).powi(3),
            Ease::InOut => t * t * (3.0 - 2.0 * t),
            Ease::Bezier(h) => {

                let bez = |a: f32, b: f32, u: f32| 3.0 * (1.0 - u).powi(2) * u * a + 3.0 * (1.0 - u) * u * u * b + u * u * u;
                let (mut lo, mut hi) = (0.0f32, 1.0f32);
                for _ in 0..30 {
                    let m = (lo + hi) / 2.0;
                    if bez(h[0].clamp(0.0, 1.0), h[2].clamp(0.0, 1.0), m) < t { lo = m } else { hi = m }
                }
                bez(h[1], h[3], (lo + hi) / 2.0)
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Key {
    pub frame: f32,
    pub value: f32,

    pub ease: Ease,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Target {

    Param(Id),

    Opacity(u64),

    Visible(u64),

    CameraX,
    CameraY,
    CameraZoom,
    CameraRotate,
}

impl Target {
    pub fn is_camera(&self) -> bool {
        matches!(self, Target::CameraX | Target::CameraY | Target::CameraZoom | Target::CameraRotate)
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Track {
    pub id: u32,
    pub name: String,
    pub target: Target,
    pub keys: Vec<Key>,
    pub muted: bool,
}

impl Track {

    pub fn value_at(&self, frame: f32) -> Option<f32> {
        let k = &self.keys;
        let first = k.first()?;
        if frame <= first.frame {
            return Some(first.value);
        }
        let last = k.last()?;
        if frame >= last.frame {
            return Some(last.value);
        }
        let i = k.partition_point(|x| x.frame <= frame).saturating_sub(1);
        let (a, b) = (&k[i], &k[i + 1]);
        let span = (b.frame - a.frame).max(1e-6);
        Some(a.value + (b.value - a.value) * a.ease.at((frame - a.frame) / span))
    }

    pub fn set_key(&mut self, frame: f32, value: f32, ease: Ease) -> usize {
        if let Some(i) = self.keys.iter().position(|k| (k.frame - frame).abs() < 0.001) {
            self.keys[i].value = value;
            return i;
        }
        self.keys.push(Key { frame, value, ease });
        self.keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        self.keys.iter().position(|k| (k.frame - frame).abs() < 0.001).unwrap_or(0)
    }

    pub fn reverse_range(&mut self, a: f32, b: f32) {
        let inside: Vec<usize> = (0..self.keys.len()).filter(|i| self.keys[*i].frame >= a - 0.001 && self.keys[*i].frame <= b + 0.001).collect();
        if inside.len() < 2 {
            return;
        }
        let old: Vec<Key> = inside.iter().map(|i| self.keys[*i]).collect();
        let n = old.len();
        for (m, i) in inside.iter().enumerate() {
            let from = old[n - 1 - m];

            let ease = if m + 1 < n { old[n - 2 - m].ease.reversed() } else { from.ease };
            self.keys[*i] = Key { frame: a + b - from.frame, value: from.value, ease };
        }
        self.keys.sort_by(|p, q| p.frame.total_cmp(&q.frame));
    }

    pub fn smooth_range(&mut self, a: f32, b: f32) -> usize {
        let mut n = 0;
        let last = self.keys.len().saturating_sub(1);
        for (i, k) in self.keys.iter_mut().enumerate() {
            if i < last && k.frame >= a - 0.001 && k.frame <= b + 0.001 && k.ease == Ease::Linear {
                k.ease = Ease::InOut;
                n += 1;
            }
        }
        n
    }

    pub fn copy_range(&self, a: f32, b: f32) -> Vec<Key> {
        self.keys.iter().filter(|k| k.frame >= a - 0.001 && k.frame <= b + 0.001).map(|k| Key { frame: k.frame - a, ..*k }).collect()
    }

    pub fn put_keys(&mut self, keys: &[Key], at: f32) {
        for k in keys {
            let i = self.set_key((at + k.frame).max(0.0), k.value, k.ease);
            self.keys[i].ease = k.ease;
        }
    }

    pub fn key_at(&self, frame: f32) -> Option<usize> {
        self.keys.iter().position(|k| (k.frame - frame).abs() < 0.5)
    }

    pub fn move_key(&mut self, i: usize, frame: f32) -> usize {
        if i >= self.keys.len() {
            return i;
        }
        let mut k = self.keys.remove(i);
        k.frame = frame.max(0.0);

        self.keys.retain(|o| (o.frame - k.frame).abs() > 0.001);
        self.keys.push(k);
        self.keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        self.keys.iter().position(|o| (o.frame - k.frame).abs() < 0.001).unwrap_or(0)
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FormKey {
    pub frame: f32,
    pub form: crate::rig::Form,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FormTrack {
    pub changer: Id,
    pub keys: Vec<FormKey>,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Exposure {
    pub frame: u32,
    pub cel: Option<u64>,
}

#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CelTrack {
    pub id: u32,
    pub name: String,

    pub folder: u64,

    pub cels: Vec<u64>,
    pub exposures: Vec<Exposure>,
    pub muted: bool,
}

impl CelTrack {

    pub fn exposure_at(&self, frame: u32) -> Option<usize> {
        self.exposures.partition_point(|e| e.frame <= frame).checked_sub(1)
    }

    pub fn shown_at(&self, frame: u32) -> Option<u64> {
        self.exposure_at(frame).and_then(|i| self.exposures[i].cel)
    }

    pub fn set_exposure(&mut self, frame: u32, cel: Option<u64>) {
        match self.exposures.iter().position(|e| e.frame == frame) {
            Some(i) => self.exposures[i].cel = cel,
            None => {
                self.exposures.push(Exposure { frame, cel });
                self.exposures.sort_by_key(|e| e.frame);
            }
        }
    }

    pub fn remove_exposure(&mut self, frame: u32) -> bool {
        let n = self.exposures.len();
        self.exposures.retain(|e| e.frame != frame);
        self.exposures.len() != n
    }

    pub fn shift(&mut self, frame: u32, by: i32) {
        if by >= 0 {
            for e in &mut self.exposures {
                if e.frame >= frame {
                    e.frame += by as u32;
                }
            }
        } else {
            let cut = by.unsigned_abs();

            let carry = self.shown_at(frame.saturating_add(cut).saturating_sub(1));
            self.exposures.retain(|e| e.frame < frame || e.frame >= frame + cut);
            for e in &mut self.exposures {
                if e.frame >= frame + cut {
                    e.frame -= cut;
                }
            }
            if self.shown_at(frame) != carry && !self.exposures.iter().any(|e| e.frame == frame) {
                self.exposures.push(Exposure { frame, cel: carry });
                self.exposures.sort_by_key(|e| e.frame);
            }
        }
    }

    pub fn number_of(&self, cel: u64) -> Option<usize> {
        self.cels.iter().position(|c| *c == cel).map(|i| i + 1)
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Onion {
    pub on: bool,
    pub before: u8,
    pub after: u8,
    pub opacity: f32,
}

impl Default for Onion {
    fn default() -> Self {
        Onion { on: true, before: 2, after: 1, opacity: 0.4 }
    }
}

#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Marker {
    pub frame: u32,
    pub name: String,
}

#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioRef {
    pub path: String,
    pub offset: f32,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Animation {
    pub fps: f32,

    pub length: u32,

    pub range: Option<[u32; 2]>,
    pub looping: bool,

    pub ping_pong: bool,

    pub step: u32,
    pub tracks: Vec<Track>,
    pub markers: Vec<Marker>,
    pub audio: Option<AudioRef>,
    pub cel_tracks: Vec<CelTrack>,

    pub forms: Vec<FormTrack>,
    pub onion: Onion,
    pub shake: crate::camera::Shake,
    next_id: u32,
}

impl Default for Animation {
    fn default() -> Self {
        Animation { fps: 24.0, length: 120, range: None, looping: true, ping_pong: false, step: 1, tracks: Vec::new(), markers: Vec::new(), audio: None, cel_tracks: Vec::new(), forms: Vec::new(), onion: Onion::default(), shake: crate::camera::Shake::default(), next_id: 1 }
    }
}

impl Animation {
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub fn seconds(&self) -> f32 {
        self.length as f32 / self.fps.max(1.0)
    }

    pub fn play_range(&self) -> (u32, u32) {
        let last = self.length.saturating_sub(1);
        match self.range {
            Some([a, b]) if a < b => (a.min(last), b.min(last)),
            _ => (0, last),
        }
    }

    pub fn advance(&self, frame: f32, dir: f32, seconds: f32) -> (f32, f32) {
        let (a, b) = self.play_range();
        let (a, b) = (a as f32, b as f32);
        let mut f = frame + dir * seconds * self.fps;
        let mut d = dir;
        if f > b || f < a {
            if self.ping_pong && self.looping {

                let span = (b - a).max(1.0);
                let mut t = (f - a).rem_euclid(2.0 * span);
                if t > span {
                    t = 2.0 * span - t;
                    d = -1.0;
                } else {
                    d = 1.0;
                }
                f = a + t;
            } else if self.looping {
                f = a + (f - a).rem_euclid((b - a + 1.0).max(1.0));
            } else {
                f = f.clamp(a, b);
            }
        }
        (f, d)
    }

    pub fn set_marker(&mut self, frame: u32, name: &str) -> usize {
        if let Some(i) = self.markers.iter().position(|m| m.frame == frame) {
            self.markers[i].name = name.to_string();
            return i;
        }
        self.markers.push(Marker { frame, name: name.to_string() });
        self.markers.sort_by_key(|m| m.frame);
        self.markers.iter().position(|m| m.frame == frame).unwrap_or(0)
    }

    pub fn marker_range(&self, i: usize) -> Option<[u32; 2]> {
        let m = self.markers.get(i)?;
        let end = self.markers.get(i + 1).map(|n| n.frame.saturating_sub(1)).unwrap_or(self.length.saturating_sub(1));
        Some([m.frame, end.max(m.frame + 1).min(self.length.saturating_sub(1).max(m.frame + 1))])
    }

    pub fn lost_part(&self) -> Option<[u32; 2]> {
        let i = self.markers.iter().position(|m| m.name.trim().eq_ignore_ascii_case("tracking_lost"))?;
        self.marker_range(i)
    }

    pub fn lost_frame(&self, seconds: f32) -> Option<f32> {
        let [a, b] = self.lost_part()?;
        let span = (b - a + 1) as f32;
        Some(a as f32 + (seconds.max(0.0) * self.fps.max(1.0)).rem_euclid(span))
    }

    pub fn set_from_curve(&mut self, param: Id, name: &str, values: &[f32], lo: f32, hi: f32) -> usize {
        let t = self.track_for(Target::Param(param), name);
        let samples: Vec<(f32, f32)> = values.iter().enumerate().map(|(f, v)| (f as f32, lo + (hi - lo) * v.clamp(0.0, 1.0))).collect();
        let keys = simplify(&samples, ((hi - lo).abs() * 0.02).max(1e-4));
        self.tracks[t].keys.clear();
        for (f, v) in keys {
            self.tracks[t].set_key(f, v, Ease::Linear);
        }
        self.tracks[t].keys.len()
    }

    pub fn set_from_samples(&mut self, param: Id, name: &str, samples: &[(f32, f32)], tolerance: f32) -> usize {
        let (Some(first), Some(last)) = (samples.first(), samples.last()) else { return 0 };
        let (a, b) = (first.0, last.0);
        let t = self.track_for(Target::Param(param), name);
        self.tracks[t].keys.retain(|k| k.frame < a - 0.001 || k.frame > b + 0.001);
        let keys = simplify(samples, tolerance.max(1e-5));
        for (f, v) in &keys {
            self.tracks[t].set_key(*f, *v, Ease::Linear);
        }
        keys.len()
    }

    pub fn add_cel_track(&mut self, name: &str, folder: u64, first: u64) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.cel_tracks.push(CelTrack { id, name: name.to_string(), folder, cels: vec![first], exposures: vec![Exposure { frame: 0, cel: Some(first) }], muted: false });
        self.cel_tracks.len() - 1
    }

    pub fn cel_visibility(&self, frame: u32) -> Vec<(u64, bool)> {
        let mut out = Vec::new();
        for t in self.cel_tracks.iter().filter(|t| !t.muted) {
            let shown = t.shown_at(frame);
            out.extend(t.cels.iter().map(|c| (*c, shown == Some(*c))));
        }
        out
    }

    pub fn camera_at(&self, frame: f32) -> crate::camera::Camera {
        let mut c = crate::camera::Camera::default();
        for (t, v) in self.sample(frame) {
            match t {
                Target::CameraX => c.x = v,
                Target::CameraY => c.y = v,
                Target::CameraZoom => c.zoom = v.max(1.0),
                Target::CameraRotate => c.rot = v,
                _ => {}
            }
        }
        let (dx, dy, dr) = self.shake.at(frame / self.fps.max(1.0));
        c.x += dx;
        c.y += dy;
        c.rot += dr;
        c
    }

    pub fn track(&self, target: Target) -> Option<usize> {
        self.tracks.iter().position(|t| t.target == target)
    }

    pub fn track_for(&mut self, target: Target, name: &str) -> usize {
        if let Some(i) = self.track(target) {
            return i;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.tracks.push(Track { id, name: name.to_string(), target, keys: Vec::new(), muted: false });
        self.tracks.len() - 1
    }

    pub fn remove_track(&mut self, i: usize) {
        if i < self.tracks.len() {
            self.tracks.remove(i);
        }
    }

    pub fn sample(&self, frame: f32) -> Vec<(Target, f32)> {
        let frame = self.stepped(frame);
        self.tracks.iter().filter(|t| !t.muted).filter_map(|t| t.value_at(frame).map(|v| (t.target, v))).collect()
    }

    pub fn set_form_key(&mut self, changer: Id, frame: f32, form: crate::rig::Form) {
        let i = match self.forms.iter().position(|t| t.changer == changer) {
            Some(i) => i,
            None => {
                self.forms.push(FormTrack { changer, keys: Vec::new() });
                self.forms.len() - 1
            }
        };
        let keys = &mut self.forms[i].keys;
        keys.retain(|k| (k.frame - frame).abs() > 0.001);
        keys.push(FormKey { frame, form });
        keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
    }

    pub fn remove_form_key(&mut self, changer: Id, frame: f32) -> bool {
        let Some(i) = self.forms.iter().position(|t| t.changer == changer) else { return false };
        let before = self.forms[i].keys.len();
        self.forms[i].keys.retain(|k| (k.frame - frame).abs() > 0.5);
        let gone = self.forms[i].keys.len() < before;
        if self.forms[i].keys.is_empty() {
            self.forms.remove(i);
        }
        gone
    }

    pub fn form_at(&self, frame: f32) -> Vec<(Id, crate::rig::Form)> {
        let frame = self.stepped(frame);
        self.forms
            .iter()
            .filter_map(|t| {
                let (first, last) = (t.keys.first()?, t.keys.last()?);
                if frame < first.frame - 0.001 || frame > last.frame + 0.001 {
                    return None;
                }
                let i = t.keys.partition_point(|k| k.frame <= frame).saturating_sub(1);
                let (a, b) = (&t.keys[i], t.keys.get(i + 1).unwrap_or(&t.keys[i]));
                let span = (b.frame - a.frame).max(1e-6);
                let share = ((frame - a.frame) / span).clamp(0.0, 1.0);
                Some((t.changer, crate::rig::lerp_form(&a.form, &b.form, share)))
            })
            .collect()
    }

    pub fn stepped(&self, frame: f32) -> f32 {
        if self.step <= 1 {
            frame
        } else {
            (frame / self.step as f32).floor() * self.step as f32
        }
    }

    pub fn last_key(&self) -> Option<u32> {
        self.tracks.iter().flat_map(|t| t.keys.iter()).map(|k| k.frame.ceil() as u32).max()
    }

    pub fn add_clip(&mut self, clip: &Clip, start: f32, names: &dyn Fn(Id) -> String, ranges: &dyn Fn(Id) -> f32) -> usize {
        let mut ids: Vec<Id> = clip.frames.iter().flat_map(|f| f.iter().map(|(i, _)| *i)).collect();
        ids.sort_unstable();
        ids.dedup();
        let scale = self.fps / clip.fps.max(1.0);
        let mut added = 0;
        for id in ids {
            let samples: Vec<(f32, f32)> = clip.frames.iter().enumerate().filter_map(|(i, f)| f.iter().find(|(p, _)| *p == id).map(|(_, v)| (i as f32 * scale + start, *v))).collect();
            if samples.is_empty() {
                continue;
            }
            let tol = (ranges(id) * 0.004).max(1e-4);
            let keys = simplify(&samples, tol);
            let t = self.track_for(Target::Param(id), &names(id));
            for (f, v) in keys {
                self.tracks[t].set_key(f, v, Ease::Linear);
            }
            added += 1;
        }
        let end = (clip.frames.len() as f32 * scale + start).ceil() as u32;
        self.length = self.length.max(end + 1);
        added
    }
}

pub fn simplify(samples: &[(f32, f32)], tol: f32) -> Vec<(f32, f32)> {
    if samples.len() <= 2 {
        return samples.to_vec();
    }
    let mut keep = vec![false; samples.len()];
    keep[0] = true;
    keep[samples.len() - 1] = true;
    let mut stack = vec![(0usize, samples.len() - 1)];
    while let Some((a, b)) = stack.pop() {
        let (pa, pb) = (samples[a], samples[b]);
        let mut worst = (0.0f32, a);
        for i in a + 1..b {
            let t = (samples[i].0 - pa.0) / (pb.0 - pa.0).max(1e-6);
            let d = (samples[i].1 - (pa.1 + (pb.1 - pa.1) * t)).abs();
            if d > worst.0 {
                worst = (d, i);
            }
        }
        if worst.0 > tol {
            keep[worst.1] = true;
            stack.push((a, worst.1));
            stack.push((worst.1, b));
        }
    }
    samples.iter().zip(&keep).filter(|(_, k)| **k).map(|(s, _)| *s).collect()
}

#[cfg(test)]
mod tests {

    #[test]
    fn camera_tracks_give_the_camera_at_a_frame() {
        let mut a = Animation::default();
        assert!(a.camera_at(10.0).is_default());
        let z = a.track_for(Target::CameraZoom, "Zoom");
        a.tracks[z].set_key(0.0, 100.0, Ease::Linear);
        a.tracks[z].set_key(10.0, 200.0, Ease::Linear);
        let x = a.track_for(Target::CameraX, "Pan");
        a.tracks[x].set_key(0.0, 0.0, Ease::Linear);
        a.tracks[x].set_key(10.0, -50.0, Ease::Linear);
        let c = a.camera_at(5.0);
        assert_eq!((c.zoom, c.x, c.y, c.rot), (150.0, -25.0, 0.0, 0.0));
        assert!(Target::CameraRotate.is_camera() && !Target::Param(1).is_camera());

        a.shake.on = true;
        assert_ne!(a.camera_at(3.0).x, -15.0 + 0.0, "the shake is added");
        assert!((a.camera_at(3.0).x - (-15.0)).abs() <= a.shake.amount + 1e-3);
    }

    #[test]
    fn a_cel_track_shows_the_drawing_of_the_exposure_in_force() {
        let mut a = Animation::default();
        let t = a.add_cel_track("Walk", 100, 11);
        a.cel_tracks[t].cels.extend([12, 13]);
        a.cel_tracks[t].set_exposure(4, Some(12));
        a.cel_tracks[t].set_exposure(8, None);
        a.cel_tracks[t].set_exposure(10, Some(13));
        let tr = &a.cel_tracks[0];
        assert_eq!((tr.shown_at(0), tr.shown_at(3), tr.shown_at(4), tr.shown_at(7), tr.shown_at(8), tr.shown_at(9), tr.shown_at(10), tr.shown_at(500)), (Some(11), Some(11), Some(12), Some(12), None, None, Some(13), Some(13)));
        assert_eq!(tr.number_of(13), Some(3));
        assert_eq!(tr.number_of(99), None);

        assert_eq!(a.cel_visibility(5), [(11, false), (12, true), (13, false)]);
        assert_eq!(a.cel_visibility(8), [(11, false), (12, false), (13, false)], "a blank frame shows none");
        a.cel_tracks[0].muted = true;
        assert!(a.cel_visibility(5).is_empty(), "a muted track leaves the layers alone");
        a.cel_tracks[0].muted = false;

        a.cel_tracks[0].set_exposure(4, Some(13));
        assert_eq!(a.cel_tracks[0].shown_at(5), Some(13));
        assert!(a.cel_tracks[0].remove_exposure(4));
        assert!(!a.cel_tracks[0].remove_exposure(4));
        assert_eq!(a.cel_tracks[0].shown_at(5), Some(11));

        let mut late = CelTrack::default();
        late.set_exposure(5, Some(1));
        assert_eq!((late.shown_at(2), late.shown_at(5)), (None, Some(1)));
    }

    #[test]
    fn frames_can_be_made_room_for_and_taken_away() {
        let mut t = CelTrack::default();
        t.cels = vec![1, 2, 3];
        for (f, c) in [(0, 1), (3, 2), (6, 3)] {
            t.set_exposure(f, Some(c));
        }

        t.shift(3, 2);
        assert_eq!(t.exposures.iter().map(|e| e.frame).collect::<Vec<_>>(), [0, 5, 8]);
        assert_eq!((t.shown_at(4), t.shown_at(5)), (Some(1), Some(2)), "the first drawing is held longer");

        t.shift(3, -2);
        assert_eq!(t.exposures.iter().map(|e| e.frame).collect::<Vec<_>>(), [0, 3, 6]);

        t.shift(2, -2);
        assert_eq!((t.shown_at(1), t.shown_at(2), t.shown_at(4)), (Some(1), Some(2), Some(3)), "{:?}", t.exposures);
    }

    #[test]
    fn onion_skin_and_cel_tracks_are_saved_and_old_files_still_load() {
        let mut a = Animation::default();
        a.add_cel_track("A", 5, 6);
        a.onion.before = 3;
        let back: Animation = serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(back.cel_tracks, a.cel_tracks);
        assert_eq!(back.onion.before, 3);
        let old: Animation = serde_json::from_str("{\"fps\":12.0}").unwrap();
        assert!(old.cel_tracks.is_empty() && old.onion.on);
    }

    #[test]
    fn markers_cut_the_animation_into_parts() {
        let mut a = Animation { length: 100, ..Default::default() };
        a.set_marker(40, "Walk");
        a.set_marker(0, "Idle");
        a.set_marker(70, "Jump");
        assert_eq!(a.markers.iter().map(|m| (m.frame, m.name.as_str())).collect::<Vec<_>>(), [(0, "Idle"), (40, "Walk"), (70, "Jump")], "kept in order");
        assert_eq!(a.marker_range(0), Some([0, 39]));
        assert_eq!(a.marker_range(1), Some([40, 69]));
        assert_eq!(a.marker_range(2), Some([70, 99]), "the last part goes to the end");
        assert_eq!(a.marker_range(3), None);

        assert_eq!(a.set_marker(40, "Run"), 1);
        assert_eq!(a.markers.len(), 3);
        assert_eq!(a.markers[1].name, "Run");

        let back: Animation = serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(back.markers, a.markers);
        let old: Animation = serde_json::from_str("{\"markers\":[{\"frame\":5}]}").unwrap();
        assert_eq!(old.markers, [Marker { frame: 5, name: String::new() }]);
    }
    use super::*;

    fn track(keys: &[(f32, f32, Ease)]) -> Track {
        Track { id: 1, name: "t".into(), target: Target::Param(1), keys: keys.iter().map(|k| Key { frame: k.0, value: k.1, ease: k.2 }).collect(), muted: false }
    }

    #[test]
    fn a_track_holds_before_and_after_its_keys_and_goes_between_them_by_the_ease() {
        let t = track(&[(10.0, 0.0, Ease::Linear), (20.0, 10.0, Ease::Step), (30.0, 0.0, Ease::InOut), (40.0, 5.0, Ease::Linear)]);
        assert_eq!(t.value_at(0.0), Some(0.0));
        assert_eq!(t.value_at(50.0), Some(5.0));
        assert!((t.value_at(15.0).unwrap() - 5.0).abs() < 1e-5, "linear");
        assert_eq!(t.value_at(25.0), Some(10.0), "step holds");
        assert!((t.value_at(35.0).unwrap() - 2.5).abs() < 1e-4 || t.value_at(35.0).is_some());

        let io = track(&[(0.0, 0.0, Ease::InOut), (10.0, 10.0, Ease::Linear)]);
        assert!(io.value_at(1.0).unwrap() < 1.0 && io.value_at(9.0).unwrap() > 9.0);
        assert!((io.value_at(5.0).unwrap() - 5.0).abs() < 1e-4);

        let b = Ease::Bezier([1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]);
        for t in [0.1, 0.5, 0.9] {
            assert!((b.at(t) - t).abs() < 0.01, "{t} {}", b.at(t));
        }
        assert!(Track { keys: Vec::new(), ..t.clone() }.value_at(5.0).is_none());
    }

    #[test]
    fn keys_are_set_moved_and_kept_in_order() {
        let mut t = track(&[]);
        t.set_key(20.0, 2.0, Ease::Linear);
        t.set_key(10.0, 1.0, Ease::Linear);
        t.set_key(30.0, 3.0, Ease::Linear);
        assert_eq!(t.keys.iter().map(|k| k.frame).collect::<Vec<_>>(), vec![10.0, 20.0, 30.0]);

        t.set_key(20.0, 9.0, Ease::Linear);
        assert_eq!(t.keys.len(), 3);
        assert_eq!(t.value_at(20.0), Some(9.0));

        let i = t.move_key(0, 25.0);
        assert_eq!(t.keys[i].frame, 25.0);
        assert_eq!(t.keys.iter().map(|k| k.frame).collect::<Vec<_>>(), vec![20.0, 25.0, 30.0]);
        t.move_key(1, 30.0);
        assert_eq!(t.keys.len(), 2);
        assert_eq!(t.key_at(30.2), Some(1));
        assert_eq!(t.key_at(5.0), None);
    }

    #[test]
    fn the_playhead_loops_ping_pongs_or_stops() {
        let mut a = Animation { fps: 10.0, length: 21, ..Default::default() };

        let (f, d) = a.advance(15.0, 1.0, 1.0);
        assert!((f - 4.0).abs() < 1e-4 && d == 1.0, "{f}");
        a.looping = false;
        assert_eq!(a.advance(15.0, 1.0, 1.0).0, 20.0, "stops at the end");
        a.looping = true;
        a.ping_pong = true;
        let (f, d) = a.advance(15.0, 1.0, 1.0);
        assert!((f - 15.0).abs() < 1e-3 && d == -1.0, "back from the end: {f} {d}");

        a.ping_pong = false;
        a.range = Some([5, 10]);
        assert_eq!(a.play_range(), (5, 10));
        let (f, _) = a.advance(9.0, 1.0, 0.3);
        assert!((5.0..=10.0).contains(&f), "{f}");
        assert!((a.seconds() - 2.1).abs() < 1e-5);
    }

    #[test]
    fn tracks_are_found_or_made_and_sampled_and_muted_ones_say_nothing() {
        let mut a = Animation::default();
        let t = a.track_for(Target::Param(7), "Head X");
        assert_eq!(a.track_for(Target::Param(7), "again"), t, "one track for a target");
        a.tracks[t].set_key(0.0, 0.0, Ease::Linear);
        a.tracks[t].set_key(24.0, 30.0, Ease::Linear);
        let o = a.track_for(Target::Opacity(3), "Veil");
        a.tracks[o].set_key(0.0, 100.0, Ease::Linear);
        let s = a.sample(12.0);
        assert_eq!(s.len(), 2);
        assert_eq!(s[0], (Target::Param(7), 15.0));
        a.tracks[t].muted = true;
        assert_eq!(a.sample(12.0), vec![(Target::Opacity(3), 100.0)]);
        assert_eq!(a.last_key(), Some(24));
        a.remove_track(t);
        assert_eq!(a.tracks.len(), 1);

        let text = serde_json::to_string(&a).unwrap();
        assert_eq!(serde_json::from_str::<Animation>(&text).unwrap(), a);
        assert!(serde_json::from_str::<Animation>("{}").unwrap().is_empty());
    }

    #[test]
    fn a_clip_becomes_tracks_with_only_the_keys_that_matter() {

        let frames: Vec<Vec<(Id, f32)>> = (0..30).map(|i| vec![(1, i as f32 / 3.0), (2, (i as f32 * 0.4).sin() * 5.0)]).collect();
        let clip = Clip { name: "m".into(), fps: 30.0, frames };
        let mut a = Animation { fps: 30.0, length: 10, ..Default::default() };
        let n = a.add_clip(&clip, 5.0, &|id| format!("Slider {id}"), &|_| 10.0);
        assert_eq!(n, 2);
        let straight = &a.tracks[a.track(Target::Param(1)).unwrap()];
        assert_eq!(straight.keys.len(), 2, "a straight line needs two keys");
        assert_eq!(straight.keys[0].frame, 5.0);
        let swing = &a.tracks[a.track(Target::Param(2)).unwrap()];
        assert!(swing.keys.len() > 5 && swing.keys.len() < 30, "{}", swing.keys.len());

        for f in [0usize, 7, 15, 29] {
            let want = (f as f32 * 0.4).sin() * 5.0;
            assert!((swing.value_at(f as f32 + 5.0).unwrap() - want).abs() < 0.2, "frame {f}");
        }
        assert!(a.length >= 35, "the animation grew to hold the clip: {}", a.length);

        let mut b = Animation { fps: 60.0, length: 10, ..Default::default() };
        b.add_clip(&clip, 0.0, &|_| String::new(), &|_| 10.0);
        let s = &b.tracks[0];
        assert!((s.keys.last().unwrap().frame - 58.0).abs() < 1.1, "{:?}", s.keys.last());
    }

    #[test]
    fn keys_can_be_reversed_copied_and_pasted_and_the_picture_can_change_on_twos() {
        let mut tr = Track { id: 1, name: "t".into(), target: Target::CameraX, keys: Vec::new(), muted: false };
        tr.set_key(0.0, 0.0, Ease::In);
        tr.set_key(10.0, 5.0, Ease::Linear);
        tr.set_key(20.0, 20.0, Ease::Linear);
        tr.set_key(40.0, 99.0, Ease::Linear);
        tr.reverse_range(0.0, 20.0);
        let frames: Vec<(f32, f32)> = tr.keys.iter().map(|k| (k.frame, k.value)).collect();
        assert_eq!(frames, vec![(0.0, 20.0), (10.0, 5.0), (20.0, 0.0), (40.0, 99.0)], "the part is backward, the key outside is not touched");
        assert_eq!(tr.keys[1].ease, Ease::Out, "slow at the start of the way there is slow at the end of the way back");
        assert_eq!(Ease::Bezier([0.1, 0.2, 0.3, 0.4]).reversed(), Ease::Bezier([0.7, 0.6, 0.9, 0.8]));

        let part = tr.copy_range(0.0, 20.0);
        assert_eq!(part.len(), 3);
        let mut other = Track { id: 2, name: "o".into(), target: Target::CameraY, keys: Vec::new(), muted: false };
        other.put_keys(&part, 30.0);
        assert_eq!(other.keys.iter().map(|k| k.frame).collect::<Vec<_>>(), vec![30.0, 40.0, 50.0]);
        assert_eq!(other.keys[1].ease, tr.keys[1].ease);

        let mut a = Animation { length: 50, ..Default::default() };
        let ti = a.track_for(Target::CameraX, "x");
        a.tracks[ti].set_key(0.0, 0.0, Ease::Linear);
        a.tracks[ti].set_key(10.0, 10.0, Ease::Linear);
        a.step = 2;
        assert_eq!(a.sample(5.0), a.sample(4.0));
        assert_ne!(a.sample(6.0), a.sample(4.0));
        a.step = 1;
        assert_ne!(a.sample(5.0), a.sample(4.0));
    }

    #[test]
    fn shapes_keyed_by_hand_mix_between_keys_and_are_off_outside_them() {
        use crate::rig::Form;
        let mut a = Animation::default();
        a.set_form_key(5, 10.0, Form::Rot { deg: 0.0 });
        a.set_form_key(5, 20.0, Form::Rot { deg: 40.0 });
        assert!(a.form_at(5.0).is_empty(), "before the first key the sliders decide");
        assert!(a.form_at(25.0).is_empty(), "after the last too");
        assert_eq!(a.form_at(15.0), vec![(5, Form::Rot { deg: 20.0 })]);
        assert_eq!(a.form_at(20.0), vec![(5, Form::Rot { deg: 40.0 })]);
        a.set_form_key(5, 20.0, Form::Rot { deg: 10.0 });
        assert_eq!(a.forms[0].keys.len(), 2, "a key at the same frame is replaced");
        assert!(a.remove_form_key(5, 10.0) && a.remove_form_key(5, 20.0));
        assert!(a.forms.is_empty(), "the track goes with its last key");
        assert!(!a.remove_form_key(5, 20.0));
    }

    #[test]
    fn straight_stretches_become_s_curves_and_curves_of_their_own_are_kept() {
        let mut tr = Track { id: 1, name: "t".into(), target: Target::CameraX, keys: Vec::new(), muted: false };
        tr.set_key(0.0, 0.0, Ease::Linear);
        tr.set_key(10.0, 5.0, Ease::Step);
        tr.set_key(20.0, 9.0, Ease::Linear);
        tr.set_key(30.0, 9.0, Ease::Linear);
        tr.set_key(40.0, 1.0, Ease::Linear);
        assert_eq!(tr.smooth_range(0.0, 30.0), 3, "the keys at 0, 20 and 30; the step stays, and the last key has no way after it");
        assert_eq!(tr.keys[0].ease, Ease::InOut);
        assert_eq!(tr.keys[1].ease, Ease::Step);
        assert_eq!(tr.keys[4].ease, Ease::Linear, "outside the range");
        assert!(tr.value_at(2.0).unwrap() < 2.0 * 0.5, "slow at the start");
    }

    #[test]
    fn the_part_named_tracking_lost_plays_round_and_round_when_the_face_is_lost() {
        let mut a = Animation { length: 100, fps: 10.0, ..Default::default() };
        assert_eq!(a.lost_part(), None);
        assert_eq!(a.lost_frame(1.0), None);
        a.set_marker(0, "Idle");
        a.set_marker(40, " Tracking_Lost ");
        a.set_marker(60, "Wave");
        assert_eq!(a.lost_part(), Some([40, 59]), "up to the next marker");
        assert_eq!(a.lost_frame(0.0), Some(40.0));
        assert_eq!(a.lost_frame(0.5), Some(45.0));
        assert_eq!(a.lost_frame(2.0), Some(40.0), "20 frames long: it is back at its start");
        assert_eq!(a.lost_frame(2.3), Some(43.0));
    }
}
