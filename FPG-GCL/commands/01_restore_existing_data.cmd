@echo off
if "%~1"=="" (
    echo Usage: 01_restore_existing_data.cmd "PATH_TO_EXISTING_Dataset_v2"
    exit /b 2
)
pushd "%~dp0.."
python tools/prepare_data.py --prepared-root "%~1"
if errorlevel 1 (
    popd
    exit /b 1
)
popd
