@echo off
rem Get llama.cpp at the pinned commit (patches\UPSTREAM) into .\llama.cpp, apply the GDX patch, then build.
rem   tools\setup_llama.bat              fetch + patch + build (tools\build_llama.bat)
rem   tools\setup_llama.bat --no-build   fetch + patch only
rem Other arguments go to tools\build_llama.bat. Safe to run again: it skips the fetch when .\llama.cpp is at
rem the pinned commit and skips the patch when it is already applied.
rem Env GOLDI_LLAMA_REPO overrides the repo URL (e.g. a local mirror). Needs: git.
setlocal
set "ROOT=%~dp0.."
set "DIR=%ROOT%\llama.cpp"
set "PATCH=%ROOT%\patches\llama.cpp-gdx.patch"
set "UP_REPO="
set "UP_COMMIT="
for /f "usebackq eol=# tokens=1,2" %%a in ("%ROOT%\patches\UPSTREAM") do set "UP_%%a=%%b"
if defined GOLDI_LLAMA_REPO set "UP_REPO=%GOLDI_LLAMA_REPO%"
if not defined UP_COMMIT goto no_upstream
set "BUILD=1"
if /i "%~1"=="--no-build" set "BUILD=0"
if "%BUILD%"=="0" shift

where git >nul 2>nul
if errorlevel 1 goto no_git

rem 1. shallow fetch of the single pinned commit
if exist "%DIR%\.git" goto have_repo
git init -q "%DIR%" || exit /b 1
rem keep LF: the patch has LF line endings
git -C "%DIR%" config core.autocrlf false || exit /b 1
rem some llama.cpp UI paths are longer than 260 chars
git -C "%DIR%" config core.longpaths true || exit /b 1
git -C "%DIR%" remote add origin "%UP_REPO%" || exit /b 1
:have_repo
set "GOT_HEAD="
for /f %%h in ('git -C "%DIR%" rev-parse HEAD 2^>nul') do set "GOT_HEAD=%%h"
if /i "%GOT_HEAD%"=="%UP_COMMIT%" goto have_commit
echo Fetching llama.cpp %UP_COMMIT% from %UP_REPO%
git -C "%DIR%" fetch --depth 1 origin %UP_COMMIT% || exit /b 1
git -C "%DIR%" -c advice.detachedHead=false checkout -q FETCH_HEAD || exit /b 1
:have_commit

rem 2. apply the patch (once)
git -C "%DIR%" apply --reverse --check "%PATCH%" >nul 2>nul
if not errorlevel 1 goto patched
git -C "%DIR%" apply --check "%PATCH%" >nul 2>nul
if errorlevel 1 goto try_delta
git -C "%DIR%" apply "%PATCH%" || exit /b 1
echo Patch applied: %PATCH%
goto build
:try_delta
rem a tree with the GDX patch from before learned eviction: add the learned-eviction part, then the flash-attention part
git -C "%DIR%" apply --check "%ROOT%\patches\learned-eviction.patch" >nul 2>nul
if errorlevel 1 goto try_delta_fa
git -C "%DIR%" apply "%ROOT%\patches\learned-eviction.patch" || exit /b 1
echo Patch updated (learned eviction added)
:try_delta_fa
rem a tree with the v0.2.0 GDX patch: add only the flash-attention change for q8_0 KV (long context)
git -C "%DIR%" apply --check "%ROOT%\patches\fa-tile-q8.patch" || goto bad_tree
git -C "%DIR%" apply "%ROOT%\patches\fa-tile-q8.patch" || exit /b 1
echo Patch updated (flash attention reads q8_0 KV in place)
goto build
:patched
echo Patch already applied
:build

rem 3. build
if "%BUILD%"=="0" exit /b 0
call "%~dp0build_llama.bat" %1 %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:no_upstream
echo Cannot read the commit from %ROOT%\patches\UPSTREAM
exit /b 1
:no_git
echo git not found. Install Git for Windows.
exit /b 1
:bad_tree
echo The patch does not apply to %DIR% (local changes?). Delete the llama.cpp folder and run this script again.
exit /b 1
