@echo off
rem GDX command: gdx ^<command^> [flags]   (see gdx help)
rem Prefer the Python launcher from python.org (py.exe): "python" can be another Python (MSYS2, an old venv) first on PATH.
py -3 -c "" >nul 2>nul || goto no_py
py -3 "%~dp0gdx.py" %*
exit /b %errorlevel%
:no_py
python "%~dp0gdx.py" %*
