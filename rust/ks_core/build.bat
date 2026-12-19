@echo off
REM Build the Rust core and copy it next to the Python sources as ks_core.pyd.
REM Needs Rust (https://rustup.rs, toolchain stable-x86_64-pc-windows-gnu) and the app's Python
REM (dist\KineSim\python) for the PyO3 build.  The GNU toolchain makes import libraries with dlltool; the
REM LLVM archiver that ships with Rust does that job when it is called dlltool.exe.
setlocal
cd /d "%~dp0"
set PATH=%USERPROFILE%\.cargo\bin;%PATH%
set KSBIN=%USERPROFILE%\.cargo\ksbin
if not exist "%KSBIN%\dlltool.exe" (
  if not exist "%KSBIN%" mkdir "%KSBIN%"
  rustup component add llvm-tools >nul 2>nul
  for /f "delims=" %%s in ('rustc --print sysroot') do copy /Y "%%s\lib\rustlib\x86_64-pc-windows-gnu\bin\llvm-ar.exe" "%KSBIN%\dlltool.exe" >nul
)
set PATH=%KSBIN%;%PATH%
if "%PYO3_PYTHON%"=="" set PYO3_PYTHON=%~dp0..\..\dist\KineSim\python\python.exe
cargo build --release || exit /b 1
copy /Y target\release\ks_core.dll ..\..\ks_core.pyd >nul
echo ks_core.pyd built
