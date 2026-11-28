@echo off
pushd "%~dp0.."
python run.py wfd45 %*
if errorlevel 1 (
    popd
    exit /b 1
)
popd
