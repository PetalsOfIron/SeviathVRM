// SPDX-License-Identifier: GPL-3.0-or-later
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::Sender;

#[cfg(test)]
thread_local! {

    pub static TEST_ROOT: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

pub fn root() -> PathBuf {
    #[cfg(test)]
    if let Some(p) = TEST_ROOT.with(|r| r.borrow().clone()) {
        return p;
    }
    if let Ok(p) = std::env::var("SEVIATH_AI_ROOT") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join("SeviathAI")
}

pub fn venv_python(root: &Path) -> PathBuf {
    if cfg!(windows) { root.join("venv").join("Scripts").join("python.exe") } else { root.join("venv").join("bin").join("python") }
}

fn site_packages(root: &Path) -> PathBuf {
    if cfg!(windows) { root.join("venv").join("Lib").join("site-packages") } else { root.join("venv").join("lib") }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub python_env: bool,
    pub packages: bool,

    pub charactergen: bool,

    pub triposr: bool,
}

impl Status {

    pub fn ready(&self) -> bool {
        self.python_env && self.packages && self.triposr
    }

    pub fn shape_ready(&self, model: crate::ai::ShapeModel) -> bool {
        match model {
            crate::ai::ShapeModel::CharacterGen => self.charactergen,
            crate::ai::ShapeModel::TripoSr => self.python_env && self.packages && self.triposr,
        }
    }

    pub fn missing(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        if !self.python_env {
            v.push("a Python environment");
        }
        if !self.packages {
            v.push("the AI packages (PyTorch, MediaPipe, Transformers...)");
        }
        if !self.triposr {
            v.push("a 3D shape model (TripoSR)");
        }
        v
    }
}

pub(crate) const TRIPOSR_ZIP: &str = "https://github.com/VAST-AI-Research/TripoSR/archive/refs/heads/main.zip";
pub(crate) const TRIPOSR_CKPT_URL: &str = "https://huggingface.co/stabilityai/TripoSR/resolve/main/model.ckpt";
pub(crate) const TRIPOSR_CONFIG_URL: &str = "https://huggingface.co/stabilityai/TripoSR/resolve/main/config.yaml";

pub fn triposr_code() -> PathBuf {
    root().join("TripoSR")
}

pub fn triposr_model_dir() -> PathBuf {
    root().join("models").join("TripoSR")
}

pub(crate) const FACE_MODEL_URL: &str = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

pub(crate) const POSE_MODEL_URL: &str = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";
pub(crate) const HAND_MODEL_URL: &str = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";

pub fn pose_model() -> PathBuf {
    root().join("models").join("pose_landmarker.task")
}

pub fn hand_model() -> PathBuf {
    root().join("models").join("hand_landmarker.task")
}

pub fn tracker_model() -> PathBuf {
    root().join("models").join("face_landmarker.task")
}

pub fn tracker_ready() -> bool {
    venv_python(&root()).exists() && tracker_model().exists()
}

pub fn status() -> Status {
    status_in(&root())
}

pub fn status_in(root: &Path) -> Status {
    let python_env = venv_python(root).exists();
    let packages = python_env && (site_packages(root).join("torch").exists() || site_packages(root).join("python3.10").join("site-packages").join("torch").exists()) && root.join("venv").exists();
    let cg = root.join("CharacterGen-code");
    let charactergen = cg.join("webui.py").exists() && cg.join("3D_Stage").join("models").exists() && cg.join("2D_Stage").join("models").exists() && root.join("CG-venv").join("Lib").join("site-packages").join("nvdiffrast").exists();
    let triposr = root.join("TripoSR").join("tsr").join("system.py").exists() && root.join("models").join("TripoSR").join("model.ckpt").exists();
    Status { python_env, packages, charactergen, triposr }
}

pub fn find_python() -> Option<Vec<String>> {
    let tries: [&[&str]; 6] = [&["py", "-3.10"], &["py", "-3.11"], &["py", "-3.12"], &["python3.10"], &["python3"], &["python"]];
    for t in tries {
        let mut cmd = Command::new(t[0]);
        cmd.args(&t[1..]).arg("--version").stdout(Stdio::piped()).stderr(Stdio::piped());
        hide_window(&mut cmd);
        if let Ok(out) = cmd.output() {
            let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
            if out.status.success() && version_ok(&text) {
                return Some(t.iter().map(|s| s.to_string()).collect());
            }
        }
    }
    None
}

pub fn version_ok(text: &str) -> bool {
    let v = text.trim().trim_start_matches("Python").trim();
    let mut parts = v.split('.');
    let (major, minor) = (parts.next().and_then(|p| p.parse::<u32>().ok()), parts.next().and_then(|p| p.parse::<u32>().ok()));
    major == Some(3) && matches!(minor, Some(10..=12))
}

fn hide_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let _ = cmd;
}

pub const PACKAGES: &[&str] = &["numpy<2", "pillow", "mediapipe==0.10.14", "transformers==4.51.3", "tokenizers==0.21.4", "trimesh", "pygltflib", "diffusers", "einops", "omegaconf", "tqdm", "accelerate", "pymeshlab", "xatlas", "safetensors", "scikit-image", "opencv-python<4.12"];
pub const TORCH: &[&str] = &["torch==2.5.1", "torchvision==0.20.1"];
pub const TORCH_INDEX: &str = "https://download.pytorch.org/whl/cu121";

pub fn unzip_stripped(bytes: &[u8], dest: &Path) -> Result<usize, String> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| format!("The download is not a zip file: {e}"))?;
    let mut n = 0;
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| e.to_string())?;
        let Some(name) = f.enclosed_name() else { continue };
        let rel: PathBuf = name.components().skip(1).collect();
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out = dest.join(rel);
        if f.is_dir() {
            std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        } else {
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            let mut buf = Vec::new();
            f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
            std::fs::write(&out, buf).map_err(|e| e.to_string())?;
            n += 1;
        }
    }
    Ok(n)
}

pub(crate) fn run_logged(mut cmd: Command, log: &Path) -> Result<(), String> {
    let file = std::fs::OpenOptions::new().create(true).append(true).open(log).map_err(|e| e.to_string())?;
    let file2 = file.try_clone().map_err(|e| e.to_string())?;
    cmd.stdout(Stdio::from(file)).stderr(Stdio::from(file2));
    hide_window(&mut cmd);
    let status = cmd.status().map_err(|e| format!("Could not start {:?}: {e}", cmd.get_program()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("A step failed ({:?}). The end of the log:\n{}", cmd.get_program(), tail(log, 6)))
    }
}

pub fn tail(log: &Path, lines: usize) -> String {
    let text = std::fs::read_to_string(log).unwrap_or_default();
    let v: Vec<&str> = text.lines().rev().filter(|l| !l.trim().is_empty()).take(lines).collect();
    v.into_iter().rev().collect::<Vec<_>>().join("\n")
}

pub fn log_path() -> PathBuf {
    root().join("setup.log")
}

pub fn fetch_triposr(step: &Sender<String>) -> Result<(), String> {
    let root = root();
    if !root.join("TripoSR").join("tsr").join("system.py").exists() {
        let _ = step.send("Downloading the TripoSR code".into());
        let zip_path = root.join("triposr.zip");
        crate::downloads::fetch_file(TRIPOSR_ZIP, &zip_path, "TripoSR code", step)?;
        let bytes = std::fs::read(&zip_path).map_err(|e| e.to_string())?;
        unzip_stripped(&bytes, &root.join("TripoSR"))?;
        let _ = std::fs::remove_file(&zip_path);
    }
    for (name, url, what) in [("config.yaml", TRIPOSR_CONFIG_URL, "TripoSR settings"), ("model.ckpt", TRIPOSR_CKPT_URL, "TripoSR model")] {
        let path = triposr_model_dir().join(name);
        if !path.exists() {
            crate::downloads::fetch_file(url, &path, what, step)?;
        }
    }
    Ok(())
}

pub fn install(step: &Sender<String>) -> Result<(), String> {
    let root = root();
    std::fs::create_dir_all(&root).map_err(|e| format!("Could not make {}: {e}", root.display()))?;
    let log = log_path();
    let have = status_in(&root);
    if !have.python_env {
        let _ = step.send("Making a Python environment".into());
        let py = find_python().ok_or("Python 3.10, 3.11 or 3.12 is needed (python.org). Install it and press the button again.")?;
        let mut cmd = Command::new(&py[0]);
        cmd.args(&py[1..]).args(["-m", "venv"]).arg(root.join("venv"));
        run_logged(cmd, &log)?;
    }
    let python = venv_python(&root);
    if !have.packages {
        let _ = step.send("Installing PyTorch (about 2.5 GB)".into());
        let mut cmd = Command::new(&python);
        cmd.args(["-m", "pip", "install", "--upgrade", "pip"]);
        run_logged(cmd, &log)?;
        let mut cmd = Command::new(&python);
        cmd.args(["-m", "pip", "install"]).args(TORCH).args(["--index-url", TORCH_INDEX]);
        run_logged(cmd, &log)?;
        let _ = step.send("Installing the other packages".into());
        let mut cmd = Command::new(&python);
        cmd.args(["-m", "pip", "install"]).args(PACKAGES);
        run_logged(cmd, &log)?;
    }
    if !have.triposr {
        fetch_triposr(step)?;
    }
    if !tracker_model().exists() {
        let _ = step.send("Downloading the face model for the camera (4 MB)".into());
        std::fs::create_dir_all(root.join("models")).map_err(|e| e.to_string())?;
        let mut cmd = Command::new("curl");
        cmd.args(["-L", "--fail", "--silent", "--show-error", "-o"]).arg(tracker_model()).arg(FACE_MODEL_URL);
        run_logged(cmd, &log)?;
    }
    for (path, url, what) in [(pose_model(), POSE_MODEL_URL, "body (9 MB)"), (hand_model(), HAND_MODEL_URL, "hand (8 MB)")] {
        if !path.exists() {
            let _ = step.send(format!("Downloading the {what} model for the camera"));
            std::fs::create_dir_all(root.join("models")).map_err(|e| e.to_string())?;
            let mut cmd = Command::new("curl");
            cmd.args(["-L", "--fail", "--silent", "--show-error", "-o"]).arg(&path).arg(url);
            run_logged(cmd, &log)?;
        }
    }

    let _ = step.send("Checking that it works".into());
    let mut cmd = Command::new(&python);
    cmd.args(["-c", "import torch, mediapipe, transformers, diffusers, trimesh; print('ok', torch.cuda.is_available())"]);
    run_logged(cmd, &log)?;
    let now = status_in(&root);
    if now.ready() { Ok(()) } else { Err(format!("Something is still missing: {}", now.missing().join(", "))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("seviath_aisetup_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn missing_files_are_found_and_said_in_words_and_complete_ones_are_ready() {
        let d = temp("status");
        let s = status_in(&d);
        assert!(!s.ready());
        assert_eq!(s.missing().len(), 3);

        let py = venv_python(&d);
        std::fs::create_dir_all(py.parent().unwrap()).unwrap();
        std::fs::write(&py, b"").unwrap();
        std::fs::create_dir_all(site_packages(&d).join("torch")).unwrap();
        let s = status_in(&d);
        assert!(s.python_env && s.packages && !s.charactergen && !s.triposr);
        assert_eq!(s.missing(), vec!["a 3D shape model (TripoSR)"]);

        std::fs::create_dir_all(d.join("TripoSR").join("tsr")).unwrap();
        std::fs::write(d.join("TripoSR").join("tsr").join("system.py"), b"").unwrap();
        assert!(!status_in(&d).ready(), "the model file is missing");
        std::fs::create_dir_all(d.join("models").join("TripoSR")).unwrap();
        std::fs::write(d.join("models").join("TripoSR").join("model.ckpt"), b"").unwrap();
        let s = status_in(&d);
        assert!(s.ready() && s.shape_ready(crate::ai::ShapeModel::TripoSr) && !s.shape_ready(crate::ai::ShapeModel::CharacterGen));

        let cg = d.join("CharacterGen-code");
        for sub in ["2D_Stage/models", "3D_Stage/models"] {
            std::fs::create_dir_all(cg.join(sub)).unwrap();
        }
        std::fs::write(cg.join("webui.py"), b"").unwrap();
        assert!(!status_in(&d).shape_ready(crate::ai::ShapeModel::CharacterGen), "its environment is missing");
        std::fs::create_dir_all(d.join("CG-venv").join("Lib").join("site-packages").join("nvdiffrast")).unwrap();
        assert!(status_in(&d).shape_ready(crate::ai::ShapeModel::CharacterGen));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn only_the_python_versions_the_packages_exist_for_are_taken() {
        for ok in ["Python 3.10.11", "Python 3.11.4\n", "Python 3.12.0"] {
            assert!(version_ok(ok), "{ok}");
        }
        for bad in ["Python 3.9.7", "Python 3.15.0", "Python 2.7.18", "nonsense", ""] {
            assert!(!version_ok(bad), "{bad}");
        }
    }

    #[test]
    fn a_github_zip_is_unpacked_without_its_first_folder() {
        use std::io::Write;
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            let o = zip::write::SimpleFileOptions::default();
            z.add_directory("Example-main/", o).unwrap();
            z.start_file("Example-main/pkg/__init__.py", o).unwrap();
            z.write_all(b"x = 1\n").unwrap();
            z.start_file("Example-main/README.md", o).unwrap();
            z.write_all(b"hello").unwrap();
            z.finish().unwrap();
        }
        let d = temp("unzip");
        let n = unzip_stripped(&buf.into_inner(), &d.join("Example")).unwrap();
        assert_eq!(n, 2);
        assert!(d.join("Example").join("pkg").join("__init__.py").exists());
        assert!(d.join("Example").join("README.md").exists());
        assert!(unzip_stripped(b"not a zip", &d).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_end_of_a_log_is_what_the_user_sees_when_a_step_fails() {
        let d = temp("log");
        let f = d.join("setup.log");
        std::fs::write(&f, "one\ntwo\n\nthree\nfour\n").unwrap();
        assert_eq!(tail(&f, 2), "three\nfour");
        assert_eq!(tail(&d.join("nothing.log"), 3), "");
        let _ = std::fs::remove_dir_all(&d);
    }
}
