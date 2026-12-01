// SPDX-License-Identifier: GPL-3.0-or-later
// SeviathVRM — type a prompt or give a picture, get a rigged, textured anime character as a VRM file (egui). Part of the SeviathStudio family, same license.


mod actions;
mod ai;
mod aigen;
mod assetview;
mod generate;
mod aibridge;
mod comfy;
mod vcam;
mod downloads;
mod anim;
mod audio;
mod aisetup;
mod setupall;
mod app;
mod blend;
mod brush;
mod camera;
mod canvas;
mod check;
mod colorpick;
mod colorprofiles;
mod doc;
mod emotes;
mod expressions;
mod hotkeys;
mod effects;
mod fill;
mod fonts;
mod filters;
mod gradient;
mod files;
mod handfont;
mod history;
mod import;
mod randomizer;
mod recorder;
mod refs;
mod rig;
mod meshfile;
mod rig3d;
mod unwrap;
mod bodyshape;
mod features;
mod fbx;
mod take;
mod meshedit;
mod meshbrush;
mod meshops;
mod hairsim;
mod animlib;
mod meshimport;
mod attach;
mod select;
mod icons;
mod layerfilter;
mod link;
mod layout;
mod light;
mod lightfx;
mod material;
mod meta;
mod motion;
mod obs;
mod oklab;
mod outputs;
mod parts;
mod pigment;
mod prepare;
mod prerig;
mod processlog;
mod settings;
mod signature;
mod shapes;
mod settings_ui;
mod snake;
mod stroke;
mod symmetry;
mod text;
mod tabs;
mod theme;
mod track;
mod vrchat;
mod trace;
mod transform;
mod vector;
mod view;
mod vrm;
mod pipeline;
mod gui;
mod wet;
mod widgets;

#[cfg(test)]
mod screens;

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--prompt" || a == "--picture" || a == "--view") {
        if let Err(e) = pipeline::cli(&args) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    // anything that goes wrong is written to a file the user can send
    std::panic::set_hook(Box::new(|info| {
        let text = format!("{info}
{}", std::backtrace::Backtrace::force_capture());
        let _ = std::fs::write(std::env::temp_dir().join("seviathvrm_crash.log"), &text);
        eprintln!("{text}");
    }));
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_title("SeviathVRM").with_inner_size([1200.0, 860.0]),
        ..Default::default()
    };
    eframe::run_native("SeviathVRM", options, Box::new(|_cc| Ok(Box::new(gui::PromptApp::new()))))
}
