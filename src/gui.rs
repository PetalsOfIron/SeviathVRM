// SPDX-License-Identifier: GPL-3.0-or-later
// The window: type words, press Generate, look at the character (drag to turn it), press Generate again for another one, and press
// Download when you like it. Nothing is written to disk until Download.

use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

use crate::pipeline::{Built, Job, anime_model, run};

enum Msg {
    Status(String),
    Done(Result<Built, String>),
}

pub struct PromptApp {
    prompt: String,
    name: String,
    seed_text: String,
    keep_picture: bool,
    status: String,
    busy: bool,
    rx: Option<Receiver<Msg>>,
    built: Option<Built>,
    yaw: f32,
    shown_yaw: f32,
    tex: Option<TextureHandle>,
    picture_tex: Option<TextureHandle>,
    show_picture: bool,
    pose: bool,
    last_picture: Option<std::path::PathBuf>,
    /// The step the worker is on (1 to 5) and when it began, for the progress bar.
    template: String,
    stage: usize,
    stage_start: std::time::Instant,
}

/// About how long each step takes in seconds: the picture, the 3D shape, the skeleton, the skin weights, the build.
const STEP_SECONDS: [f32; 4] = [70.0, 14.0, 20.0, 12.0];

fn progress(stage: usize, since: f32) -> f32 {
    let total: f32 = STEP_SECONDS.iter().sum();
    let before: f32 = STEP_SECONDS.iter().take(stage.saturating_sub(1)).sum();
    let now = STEP_SECONDS.get(stage.saturating_sub(1)).map(|d| (since / d).min(0.95) * d).unwrap_or(0.0);
    ((before + now) / total).clamp(0.0, 0.99)
}

impl PromptApp {
    pub fn new() -> Self {
        Self {
            prompt: "long silver hair, blue eyes, white and gold dress".into(),
            name: "Character".into(),
            seed_text: String::new(),
            keep_picture: false,
            status: "Type what the character looks like and press Generate.".into(),
            busy: false,
            rx: None,
            built: None,
            yaw: 180.0,
            shown_yaw: f32::NAN,
            tex: None,
            picture_tex: None,
            show_picture: false,
            pose: false,
            last_picture: None,
            template: crate::pipeline::template_names().first().cloned().unwrap_or_else(|| "fem_vroid".into()),
            stage: 0,
            stage_start: std::time::Instant::now(),
        }
    }

    fn start(&mut self) {
        let (tx, rx) = channel();
        let seed = self.seed_text.trim().parse().ok();
        // "Same picture again" re-makes the 3D from the picture just drawn
        let picture = if self.keep_picture { self.last_picture.clone() } else { None };
        let job = Job { prompt: self.prompt.clone(), name: self.name.clone(), out_dir: std::env::temp_dir(), seed, picture, model: anime_model(), shape: None, template: self.template.clone() };
        if let Some(b) = &self.built {
            let p = std::env::temp_dir().join("seviathvrm_last_picture.png");
            if b.picture.save(&p).is_ok() {
                self.last_picture = Some(p);
            }
        }
        self.busy = true;
        self.stage = 1;
        self.stage_start = std::time::Instant::now();
        self.rx = Some(rx);
        let tx2 = Arc::new(Mutex::new(tx));
        let tx3 = tx2.clone();
        std::thread::spawn(move || {
            let say = move |s: &str| {
                let _ = tx3.lock().map(|t| t.send(Msg::Status(s.to_string())));
            };
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&job, &say))).unwrap_or_else(|e| {
                let why = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                Err(format!("The program hit a bug: {why}"))
            });
            let _ = tx2.lock().map(|t| t.send(Msg::Done(r)));
        });
    }

    fn save(&mut self, vrm1: bool) {
        let Some(b) = &self.built else { return };
        let (bytes, tag) = if vrm1 { (&b.vrm1, "") } else { (&b.vrm0, "_vrm0") };
        let file = format!("{}{}.vrm", self.name.trim(), tag);
        if let Some(path) = rfd::FileDialog::new().set_file_name(&file).add_filter("VRM", &["vrm"]).save_file() {
            self.status = match std::fs::write(&path, bytes) {
                Ok(()) => format!("Saved {}", path.display()),
                Err(e) => format!("Could not save: {e}"),
            };
        }
    }
}

fn to_texture(ctx: &egui::Context, name: &str, img: &image::RgbaImage) -> TextureHandle {
    let ci = ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
    ctx.load_texture(name, ci, TextureOptions::LINEAR)
}

impl eframe::App for PromptApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        if let Some(rx) = &self.rx {
            while let Ok(m) = rx.try_recv() {
                match m {
                    Msg::Status(s) => {
                        if let Some(n) = s.chars().next().and_then(|c| c.to_digit(10)) {
                            if n as usize != self.stage {
                                self.stage = n as usize;
                                self.stage_start = std::time::Instant::now();
                            }
                        }
                        self.status = s;
                    }
                    Msg::Done(Ok(b)) => {
                        self.status = "Done. Turn it with the mouse, press Generate for another one, or Download this one.".into();
                        self.picture_tex = Some(to_texture(ctx, "picture", &b.picture));
                        self.built = Some(b);
                        self.shown_yaw = f32::NAN;
                        self.busy = false;
                    }
                    Msg::Done(Err(e)) => {
                        self.status = format!("It did not work: {e}");
                        self.busy = false;
                    }
                }
            }
            if self.busy {
                ctx.request_repaint_after(std::time::Duration::from_millis(300));
            }
        }

        egui::Panel::left("controls").min_size(300.0).show(ui, |ui| {
            ui.heading("SeviathVRM");
            ui.label("What does the character look like?");
            ui.add(egui::TextEdit::multiline(&mut self.prompt).desired_rows(5).desired_width(f32::INFINITY));
            ui.horizontal(|ui| {
                ui.label("Name");
                ui.text_edit_singleline(&mut self.name);
            });
            ui.horizontal(|ui| {
                ui.label("Seed");
                ui.add(egui::TextEdit::singleline(&mut self.seed_text).hint_text("random").desired_width(90.0));
            });
            ui.horizontal(|ui| {
                ui.label("Body");
                for n in crate::pipeline::template_names() {
                    ui.selectable_value(&mut self.template, n.clone(), n);
                }
            });
            ui.add_enabled(self.built.is_some(), egui::Checkbox::new(&mut self.keep_picture, "Keep this picture, make the 3D again"));
            ui.add_space(6.0);
            if ui.add_enabled(!self.busy, egui::Button::new(if self.built.is_some() { "Generate again" } else { "Generate" }).min_size(egui::vec2(280.0, 36.0))).clicked() {
                self.start();
            }
            ui.add_space(6.0);
            ui.add_enabled_ui(self.built.is_some() && !self.busy, |ui| {
                if ui.add(egui::Button::new("Download VRM").min_size(egui::vec2(280.0, 32.0))).clicked() {
                    self.save(true);
                }
            });
            ui.add_space(8.0);
            if self.busy {
                let f = progress(self.stage, self.stage_start.elapsed().as_secs_f32());
                ui.add(egui::ProgressBar::new(f).show_percentage().animate(true));
            }
            ui.label(&self.status);
            ui.separator();
            ui.small("Needs the graphics card: close games first. Only one job at a time.");
        });

        egui::CentralPanel::default().show(ui, |ui| {
            let Some(b) = &self.built else {
                ui.centered_and_justified(|ui| ui.label(if self.busy { "Working..." } else { "Your character will appear here." }));
                return;
            };
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.show_picture, false, "3D preview");
                ui.selectable_value(&mut self.show_picture, true, "Drawn picture");
                if !self.show_picture {
                    ui.checkbox(&mut self.pose, "Arms down, head turned");
                    if ui.button("Front").clicked() {
                        self.yaw = 180.0;
                    }
                    if ui.button("Back").clicked() {
                        self.yaw = 0.0;
                    }
                }
            });
            let avail = ui.available_size();
            if self.show_picture {
                if let Some(t) = &self.picture_tex {
                    ui.add(egui::Image::new(t).max_size(avail).shrink_to_fit());
                }
                return;
            }
            let (w, h) = (((avail.y * 0.62) as u32).clamp(200, 900), (avail.y as u32).clamp(300, 1400));
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(w as f32, h as f32), egui::Sense::drag());
            if resp.dragged() {
                self.yaw += resp.drag_delta().x * 0.6;
            }
            let key = self.yaw + if self.pose { 0.001 } else { 0.0 };
            if self.tex.is_none() || self.shown_yaw != key {
                let pose: &[(&str, f32)] = if self.pose { &[("leftUpperArm", -60.0), ("rightUpperArm", 60.0), ("head", 12.0)] } else { &[] };
                let img = crate::vrm::preview::render_posed(&b.model, self.yaw, w, h, &[], pose);
                self.tex = Some(to_texture(ctx, "preview", &img));
                self.shown_yaw = key;
            }
            if let Some(t) = &self.tex {
                egui::Image::new(t).paint_at(ui, rect);
            }
        });
    }
}
