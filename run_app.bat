@echo off
rem Start the local app (run setup.bat once first). Nothing is sent to the internet: the models load from this PC.
rem Extra options pass through, e.g.  run_app.bat --models tiny   or   run_app.bat --translator it2_1b
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set GRADIO_ANALYTICS_ENABLED=False
echo Starting... open http://127.0.0.1:7860 when it says "Running on local URL".
.venv\Scripts\python.exe app.py %*
