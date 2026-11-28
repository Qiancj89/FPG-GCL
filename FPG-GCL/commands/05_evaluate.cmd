@echo off
pushd "%~dp0.."
python run.py evaluate %*
if errorlevel 1 (
    popd
    exit /b 1
)
popd
