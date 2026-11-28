@echo off
pushd "%~dp0.."
python run.py frozen_baselines %*
if errorlevel 1 (
    popd
    exit /b 1
)
popd
