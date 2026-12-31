@echo off
rem Windows build of the patched llama.cpp in .\llama.cpp (CUDA). Run from any folder.
rem Run tools\setup_llama.bat first: it fetches llama.cpp, applies the patch and calls this script.
rem Needs: Visual Studio 2022 or Build Tools with the C++ workload, CUDA toolkit 12.x or newer (CUDA_PATH set).
rem CMake and Ninja come with Visual Studio ("pip install cmake ninja" in .venv also works).
rem Optional env: CUDA_ARCH (default native, e.g. 86 for RTX 30xx, 89 for RTX 40xx; a list like 75-real;86-real works),
rem JOBS (default: all cores), GGML_NATIVE (default ON; OFF = portable CPU code).
rem Extra arguments go to "cmake --build". After a CUDA_ARCH change, delete llama.cpp\build first.
rem Keep the Program Files x86 path out of ( ) blocks: cmd ends a block at the ")" in that path.
setlocal
set "ROOT=%~dp0.."
set "SRC=%ROOT%\llama.cpp"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR_FILE=%TEMP%\goldi_vsdir.txt"

if not exist "%SRC%\CMakeLists.txt" goto no_src

rem Find the MSVC compiler: already on PATH (developer prompt), else load vcvars64 via vswhere.
rem cl alone is not enough: the link step also needs rc.exe from the Windows SDK.
where cl >nul 2>nul || goto load_vs
where rc >nul 2>nul || goto load_vs
goto have_cl
:load_vs
if not exist "%VSWHERE%" goto no_vs
"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VSDIR_FILE%"
set "VSDIR="
set /p VSDIR=<"%VSDIR_FILE%"
del "%VSDIR_FILE%" >nul 2>nul
if not defined VSDIR goto no_vs
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
:have_cl

rem use the Visual Studio compiler even when another one (MSYS2 gcc, MinGW) is on PATH
set "CC=cl"
set "CXX=cl"
if not defined CUDA_PATH goto no_cuda
set "PATH=%CUDA_PATH%\bin;%PATH%"
if exist "%ROOT%\.venv\Scripts\cmake.exe" set "PATH=%ROOT%\.venv\Scripts;%PATH%"
where cmake >nul 2>nul || goto no_cmake
where ninja >nul 2>nul || goto no_cmake
if not defined CUDA_ARCH set CUDA_ARCH=native
if not defined JOBS set JOBS=%NUMBER_OF_PROCESSORS%
rem GGML_NATIVE=OFF builds portable CPU code (for a package that runs on other PCs); default ON = this CPU only
if not defined GGML_NATIVE set GGML_NATIVE=ON

cd /d "%SRC%"
if not exist build\build.ninja cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="%CUDA_ARCH%" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_NATIVE=%GGML_NATIVE% || exit /b 1
cmake --build build --config Release -j %JOBS% --target llama-server llama-bench llama-cli %* || exit /b 1
echo.
echo Built: %SRC%\build\bin\llama-server.exe
exit /b 0

:no_cmake
echo error: cmake or ninja not found.
echo   Install them with:  python -m pip install cmake ninja   (then open a new prompt)
echo   or add "C++ CMake tools for Windows" in the Visual Studio Installer.
echo   No compiler at all? Use the prebuilt server:  gdx setup --prebuilt
exit /b 1

:no_src
echo llama.cpp source not found at %SRC%. Run tools\setup_llama.bat first.
exit /b 1
:no_vs
echo Visual Studio 2022 with the C++ tools not found. Install the "Desktop development with C++" workload.
exit /b 1
:no_cuda
echo CUDA toolkit not found: install it. CUDA_PATH must be set.
exit /b 1
