// SPDX-License-Identifier: GPL-3.0-or-later
// Prompt to VRM: the words become a picture of an anime character (Animagine XL 4.0, in a T-pose), the picture becomes a 3D shape
// (CharacterGen, or TripoSR when that is not installed), and the shape becomes a textured, rigged VRM with face shapes, hair springs and
// fingers (our own VRM engine in `vrm/`). One job at a time: the graphics card has 8 GB.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::RgbaImage;

use crate::ai::{ShapeModel, helper_folder, make_shape};
use crate::aigen::{PictureRequest, generate_pictures};
use crate::doc::{Document, LayerKind};
use crate::rig::Rig;
use crate::vrm::export::{Format, export, validate};
use crate::vrm::model::{Options, build_any};
use crate::vrm::shape::{CharViews, Shape};

/// The picture model used when none is given: Animagine XL 4.0 (SDXL, made for anime characters). Downloaded the first time.
pub fn anime_model() -> String {
    crate::aisetup::root().join("models/animagine/animagine-xl-4.0-opt.safetensors").to_string_lossy().to_string()
}

const NEGATIVE: &str = "lowres, bad anatomy, bad hands, text, error, missing finger, extra digits, fewer digits, cropped, worst quality, low quality, jpeg artifacts, signature, watermark, username, blurry, multiple views, gradient background, floor, reflection, shadow on floor, scenery, text";

/// What the user asked for.
#[derive(Clone, Debug)]
pub struct Job {
    pub prompt: String,
    pub name: String,
    pub out_dir: PathBuf,
    pub seed: Option<u32>,
    /// Use a picture that is already made instead of asking the picture AI (a PNG).
    pub picture: Option<PathBuf>,
    pub model: String,
    /// Use a 3D shape that is already made (a GLB) instead of making it again (for testing).
    pub shape: Option<PathBuf>,
    /// The template body: the name of a file in the templates folder (Emi, Sem).
    pub template: String,
}

/// What was made, held in memory: nothing is saved until the user presses Download.
pub struct Built {
    pub model: Arc<crate::vrm::model::Model3d>,
    pub picture: RgbaImage,
    pub vrm1: Vec<u8>,
    pub vrm0: Vec<u8>,
}

fn uncut_doc(img: &RgbaImage) -> Document {
    let mut d = Document::new(img.width(), img.height());
    let mut l = d.new_layer("Character", LayerKind::Raster);
    l.tiles = crate::files::tiles_from_rgba(img, 0, 0, img.width(), img.height());
    l.rev += 1;
    d.layers.insert(0, l);
    d.mark_all_dirty();
    d
}

/// The words for the picture AI: the user's words inside what a rig needs (one character, the whole body, facing the front, plain background).
pub fn full_prompt(user: &str) -> String {
    format!("1girl, solo, full body, from head to toes, standing, t-pose, arms out to the sides, hands visible, facing viewer, simple white background, wide margin, {}, masterpiece, high score, great score, absurdres", user.trim())
}

/// Which edge of the picture the character touches (a hand, a foot, hair or cloth that is cut off), if any.
pub fn cut_off_at(img: &RgbaImage) -> Option<&'static str> {
    let (w, h) = img.dimensions();
    let solid = |x: u32, y: u32| img.get_pixel(x, y).0[3] > 128;
    // more than a sliver (a few pixels of floor or a stray hair) touching the edge
    let limit = 14;
    if (0..h).filter(|y| solid(0, *y)).count() > limit {
        return Some("left side");
    }
    if (0..h).filter(|y| solid(w - 1, *y)).count() > limit {
        return Some("right side");
    }
    if (0..w).filter(|x| solid(*x, 0)).count() > limit {
        return Some("top");
    }
    if (0..w).filter(|x| solid(*x, h - 1)).count() > limit {
        return Some("bottom");
    }
    None
}

const CUTOUT_SCRIPT: &str = include_str!("../tools/ai/cutout.py");

/// The character cut out of its background by the anime segmentation model; when that is not available, by the plain background remover.
pub fn cut_out(picture: &RgbaImage) -> RgbaImage {
    let dir = helper_folder();
    let try_ai = || -> Result<RgbaImage, String> {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let script = dir.join("cutout.py");
        std::fs::write(&script, CUTOUT_SCRIPT).map_err(|e| e.to_string())?;
        let (inp, out) = (dir.join("cutout_in.png"), dir.join("cutout_out.png"));
        picture.save(&inp).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&out);
        let py = crate::ai::charactergen_python();
        crate::ai::run_json(&py.to_string_lossy(), &script, &["--image".into(), inp.to_string_lossy().to_string(), "--out".into(), out.to_string_lossy().to_string()])?;
        Ok(image::open(&out).map_err(|e| e.to_string())?.to_rgba8())
    };
    try_ai().unwrap_or_else(|_| crate::rig::uncut::cut_out_background(picture))
}

/// The picture twice as big and sharp (Real-ESRGAN anime), so that the textures made from it are crisp. The picture itself when that is not possible.
pub fn sharpen(picture: &RgbaImage, python: &str, say: &dyn Fn(&str)) -> RgbaImage {
    say("2/4 Making the picture sharp...");
    let dir = helper_folder();
    let try_it = || -> Result<RgbaImage, String> {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let script = dir.join("upscale.py");
        std::fs::write(&script, UPSCALE_SCRIPT).map_err(|e| e.to_string())?;
        let (inp, out) = (dir.join("upscale_in.png"), dir.join("upscale_out.png"));
        picture.save(&inp).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&out);
        crate::ai::run_json(python, &script, &["--image".into(), inp.to_string_lossy().to_string(), "--out".into(), out.to_string_lossy().to_string(), "--scale".into(), "2".into()])?;
        Ok(image::open(&out).map_err(|e| e.to_string())?.to_rgba8())
    };
    try_it().unwrap_or_else(|e| {
        eprintln!("sharpening skipped: {e}");
        picture.clone()
    })
}

pub fn run(job: &Job, say: &dyn Fn(&str)) -> Result<Built, String> {
    let python = crate::aisetup::venv_python(&crate::aisetup::root()).to_string_lossy().to_string();

    // 1. the picture
    let mut body_seed: u32 = job.seed.unwrap_or(1);
    let picture = match &job.picture {
        Some(p) => {
            let img = cut_out(&image::open(p).map_err(|e| format!("Could not read {}: {e}", p.display()))?.to_rgba8());
            img
        }
        None => {
            say("1/4 Drawing the character (about one minute)...");
            let req = PictureRequest {
                prompt: full_prompt(&job.prompt),
                negative: NEGATIVE.into(),
                count: 1,
                seed: job.seed,
                steps: 28,
                guidance: 5.0,
                size: (1152, 1216),
                pose: "t-pose",
                checkpoint: Some(job.model.clone()),
                lora: None,
            };
            cut_out(&generate_pictures(&python, &req)?.0.remove(0))
        }
    };

    let picture = sharpen(&picture, &python, say);

    // 2. the template (a VRoid-style model with its rig, face shapes and swaying hair, skirt and bust) takes the colours of the drawing
    say("3/4 Building the character...");
    let dir = helper_folder();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for (name, text) in [("vrmkit.py", VRMKIT_SCRIPT), ("hairgen.py", HAIRGEN_SCRIPT), ("hairgen2.py", HAIRGEN2_SCRIPT), ("clothgen.py", CLOTHGEN_SCRIPT), ("extrasgen.py", EXTRASGEN_SCRIPT), ("dressgen.py", DRESSGEN_SCRIPT)] {
        std::fs::write(dir.join(name), text).map_err(|e| e.to_string())?;
    }
    let script = dir.join("generate.py");
    std::fs::write(&script, GENERATE_SCRIPT).map_err(|e| e.to_string())?;
    let (cut_png, out_vrm) = (dir.join("restyle_picture.png"), dir.join("restyled.vrm"));
    picture.save(&cut_png).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&out_vrm);
    let template = template_path(&job.template)?;
    let py = crate::ai::charactergen_python();
    let py = if py.exists() { py.to_string_lossy().to_string() } else { python.clone() };
    let face_json = find_face_json(&picture, &python);
    let mut args: Vec<String> = ["--base", &template.to_string_lossy(), "--picture", &cut_png.to_string_lossy(), "--out", &out_vrm.to_string_lossy(), "--name", &job.name, "--prompt", &job.prompt, "--seed", &body_seed.to_string()].iter().map(|s| s.to_string()).collect();
    if let Some(f) = face_json {
        args.push("--face".into());
        args.push(f);
    }
    crate::ai::run_json(&py, &script, &args)?;
    let vrm1 = std::fs::read(&out_vrm).map_err(|e| format!("The model was not made: {e}"))?;
    if let Err(e) = validate(&vrm1) {
        eprintln!("check: {e}");
    }

    // 3. a picture of it to look at
    say("4/4 Making the preview...");
    let m = crate::vrm::vrmview::load(&vrm1)?;
    Ok(Built { model: Arc::new(m), picture, vrm1, vrm0: Vec::new() })
}

const UPSCALE_SCRIPT: &str = include_str!("../tools/ai/upscale.py");
/// The eyes and the mouth of the character (Grounding DINO, which reads drawings), as JSON for the generator. None when the finder is not there.
fn find_face_json(picture: &RgbaImage, python: &str) -> Option<String> {
    let (mut y0, mut y1, mut x0, mut x1) = (u32::MAX, 0u32, u32::MAX, 0u32);
    for (x, y, p) in picture.enumerate_pixels() {
        if p.0[3] > 128 {
            y0 = y0.min(y);
            y1 = y1.max(y);
            x0 = x0.min(x);
            x1 = x1.max(x);
        }
    }
    if y1 <= y0 {
        return None;
    }
    let h = (y1 - y0) as f32;
    let crop = [x0 as f32 + 0.25 * (x1 - x0) as f32, y0 as f32, 0.5 * (x1 - x0) as f32, 0.3 * h];
    match crate::ai::find_face(python, picture, crop, "dino") {
        Ok(f) => Some(format!(r#"{{"eye_l":[{},{}],"eye_r":[{},{}],"mouth":[{},{}],"eye_w":{},"mouth_w":{}}}"#, f.eye_l[0], f.eye_l[1], f.eye_r[0], f.eye_r[1], f.mouth[0], f.mouth[1], f.eye_w, f.mouth_w)),
        Err(e) => {
            eprintln!("face finder: {e}");
            None
        }
    }
}

const GENERATE_SCRIPT: &str = include_str!("../tools/ai/generate.py");
const VRMKIT_SCRIPT: &str = include_str!("../tools/ai/vrmkit.py");
const HAIRGEN_SCRIPT: &str = include_str!("../tools/ai/hairgen.py");
const HAIRGEN2_SCRIPT: &str = include_str!("../tools/ai/hairgen2.py");
const CLOTHGEN_SCRIPT: &str = include_str!("../tools/ai/clothgen.py");
const EXTRASGEN_SCRIPT: &str = include_str!("../tools/ai/extrasgen.py");
const DRESSGEN_SCRIPT: &str = include_str!("../tools/ai/dressgen.py");

/// The template models: `templates/<Name>.vrm` next to the program (or in the project folder while developing).
pub fn template_names() -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for dir in template_dirs() {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "vrm") {
                    if let Some(n) = p.file_stem() {
                        let n = n.to_string_lossy().to_string();
                        if !v.contains(&n) {
                            v.push(n);
                        }
                    }
                }
            }
        }
    }
    v.sort();
    v
}

fn template_dirs() -> Vec<PathBuf> {
    let mut d = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        for up in 0..4 {
            if let Some(a) = exe.ancestors().nth(up + 1) {
                d.push(a.join("templates"));
            }
        }
    }
    d
}

fn template_path(name: &str) -> Result<PathBuf, String> {
    for dir in template_dirs() {
        let p = dir.join(format!("{name}.vrm"));
        if p.exists() {
            return Ok(p);
        }
    }
    Err(format!("The template model {name}.vrm was not found in a templates folder next to the program."))
}

/// `seviathvrm --prompt "silver hair, blue eyes, school uniform" --out C:\folder [--name Mia] [--seed 1] [--picture file.png]`
pub fn cli(args: &[String]) -> Result<(), String> {
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    // only look at a VRM file: --view file.vrm --shot sheet.png
    if let Some(v) = get("--view") {
        let m = crate::vrm::vrmview::load(&std::fs::read(&v).map_err(|e| e.to_string())?)?;
        return render_sheet(&m, &get("--shot").unwrap_or_else(|| "view.png".into()));
    }
    let job = Job {
        prompt: get("--prompt").unwrap_or_default(),
        name: get("--name").unwrap_or_else(|| "Character".into()),
        out_dir: get("--out").map(PathBuf::from).unwrap_or_else(|| Path::new("seviathvrm_out").to_path_buf()),
        seed: get("--seed").and_then(|s| s.parse().ok()),
        picture: get("--picture").map(PathBuf::from),
        model: get("--model").unwrap_or_else(anime_model),
        shape: get("--shape").map(PathBuf::from),
        template: get("--template").unwrap_or_else(|| "fem_vroid".into()),
    };
    if job.prompt.trim().is_empty() && job.picture.is_none() {
        return Err("Give --prompt \"words\" (or --picture file.png).".into());
    }
    let r = run(&job, &|s| eprintln!("{s}"))?;
    std::fs::create_dir_all(&job.out_dir).map_err(|e| e.to_string())?;
    let safe: String = job.name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    for (file, bytes) in [(format!("{safe}.vrm"), &r.vrm1)] {
        let p = job.out_dir.join(file);
        std::fs::write(&p, bytes).map_err(|e| e.to_string())?;
        println!("{}", p.display());
    }
    r.picture.save(job.out_dir.join(format!("{safe}_picture.png"))).map_err(|e| e.to_string())?;
    if let Some(shot) = get("--shot") {
        return render_sheet(&r.model, &shot);
    }
    Ok(())
}

pub fn render_sheet(model: &crate::vrm::model::Model3d, shot: &str) -> Result<(), String> {
    {
        let (w, h) = (500u32, 900u32);
        let mut sheet = image::RgbaImage::new(w * 5, h);
        let views: [(f32, Vec<(&str, f32)>); 5] = [(0.0, vec![]), (90.0, vec![]), (180.0, vec![]), (0.0, vec![("leftUpperArm", -60.0), ("rightUpperArm", 60.0), ("leftUpperLeg", -20.0), ("head", 10.0)]), (35.0, vec![("leftUpperLeg", -25.0), ("rightUpperLeg", 25.0)])];
        for (k, (yaw, pose)) in views.iter().enumerate() {
            let v = crate::vrm::preview::render_posed(model, *yaw, w, h, &[], pose);
            image::imageops::replace(&mut sheet, &v, (k as u32 * w) as i64, 0);
        }
        sheet.save(shot).map_err(|e| e.to_string())?;
    }
    Ok(())
}
