@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "ROTATION_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "ROTATION_PYTHON=.venv\Scripts\python.exe"
if exist ".runtime\python\python.exe" set "ROTATION_PYTHON=.runtime\python\python.exe"
set "LEAP_EXECUTE=--execute"
if /i "%~1"=="--check" set "LEAP_EXECUTE="
"%ROTATION_PYTHON%" -X utf8 -B -c "import sys; sys.path.insert(0, '.'); from current_motion_entry_20261125 import prepare_imports; prepare_imports(); from leap_keyboard_rotate_grip_fast_return_3x_20261201 import main; sys.exit(main(sys.argv[1:]))" %LEAP_EXECUTE%
set "LEAP_RESULT=%ERRORLEVEL%"
if defined LEAP_EXECUTE pause
exit /b %LEAP_RESULT%
