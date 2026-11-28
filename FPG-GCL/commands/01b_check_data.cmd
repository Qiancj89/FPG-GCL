@echo off
pushd "%~dp0.."
python tools/check_data.py %*
if errorlevel 1 (
    popd
    exit /b 1
)
popd
