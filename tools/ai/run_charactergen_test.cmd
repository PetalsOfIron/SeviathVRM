@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set TORCH_CUDA_ARCH_LIST=8.6
set DISTUTILS_USE_SDK=1
set MSSdk=1
set VIEWS=
if exist "C:\Users\user\Projects\seviathstudio-rs\target\gen\cg_views\front.png" set VIEWS=--views-in "C:\Users\user\Projects\seviathstudio-rs\target\gen\cg_views"
if not defined VIEWS set VIEWS=--views-out "C:\Users\user\Projects\seviathstudio-rs\target\gen\cg_views"
"C:\Users\user\SeviathAI\CG-venv\Scripts\python.exe" "C:\Users\user\Projects\seviathstudio-rs\tools\ai\shape_charactergen.py" --image "C:\Users\user\Projects\seviathstudio-rs\target\gen\c2\gen_3.png" --out "C:\Users\user\Projects\seviathstudio-rs\target\gen\cg_shape.glb" --repo "C:\Users\user\SeviathAI\CharacterGen-code" %VIEWS% > "C:\Users\user\Projects\seviathstudio-rs\target\gen\cg_run.log" 2>&1
echo done, see target\gen\cg_run.log
