# SeviathVRM

Open-source app that turns **a prompt or a picture into a rigged, textured anime character as a VRM file**, for VTubers: a full humanoid rig with fingers, face shapes for blink and mouth, swaying hair and clothes (spring bones), and clothes and hair made from your picture. Native Rust, built with [egui](https://github.com/emilk/egui). Part of the SeviathStudio family of apps.

You type a prompt (or give a picture), the app draws the character with an anime picture model (Animagine XL 4.0), fits a VRoid-style body to it, paints the clothes and builds the hair, and shows a live preview. **Download VRM** saves the file only when you click it; **Generate again** makes a new one.

## Build and run

1. Install Rust: <https://rustup.rs> (Windows also needs the Visual Studio C++ Build Tools).
2. In this folder: `cargo run --release`. The program is then at `target/release/seviathvrm(.exe)`.

The AI tools (Python, PyTorch, the picture model) are not shipped: they are large and have their own licences. The app sets them up in a folder called `SeviathAI` in your home folder the first time, after you accept the licences, and the models are downloaded when first used. An NVIDIA graphics card with 8 GB is enough, one picture job at a time.

## License

SeviathVRM is free software: you can redistribute it and/or modify it under the terms of the **GNU General Public License, version 3 or (at your option) any later version** — see [COPYING](COPYING). Every source file carries `SPDX-License-Identifier: GPL-3.0-or-later`.

- Modified versions you share must publish their source under the same license.
- Characters you make with the app are yours; the GPL covers the program code, not your output.
- The picture model, the other AI models and the VRoid-made parts keep their own licences (Animagine XL 4.0: CreativeML Open RAIL++-M; Real-ESRGAN: BSD-3; HairDeck: Apache-2.0; SAM 3 and DINOv3: Meta licences you accept yourself). Third-party libraries and fonts keep their own GPL-compatible licences.

## Information

**Created by Seviath** — X (apps): <https://x.com/SnakeSeviath> · X (art): <https://x.com/SMadNa5>
