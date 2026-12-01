@echo off
rem One-time setup on a new Windows PC: Python packages, the translator's packages, the sentiment models, and a test.
rem Run it from the project folder (double-click works). Needs Python 3.10-3.12 and internet for this one run.
rem The model folders are not on GitHub: copy them into outputs\ first (see "Files to copy" in README.md).
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo.
echo === 1/6 Python
set "PY="
py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
if not defined PY py -3.10 -c "import sys" >nul 2>&1 && set "PY=py -3.10"
if not defined PY python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Python 3.10, 3.11 or 3.12 was not found. Install 3.12 from https://www.python.org/downloads/ ^(tick "Add to PATH"^) and run this again.
    goto :fail
)
%PY% --version

echo.
echo === 2/6 Virtual environment in .venv
if not exist .venv\Scripts\python.exe (
    %PY% -m venv .venv || goto :fail
)
set "VPY=%CD%\.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip --quiet || goto :fail

echo.
echo === 3/6 PyTorch
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo NVIDIA GPU found: installing the CUDA build.
    "%VPY%" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || goto :fail
) else (
    echo No NVIDIA GPU found: installing the CPU build ^(everything works, translation is slower^).
    "%VPY%" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu || goto :fail
)

echo.
echo === 4/6 Project packages, and the translator's packages in .deps_mt
"%VPY%" -m pip install -r requirements.txt || goto :fail
"%VPY%" -m pip install --upgrade --target .deps_mt --no-deps -r requirements-translator.txt || goto :fail

echo.
echo === 5/6 Model folders
set "MISSING=0"
if exist outputs\ours_tiny_subs\model.pt (echo   found  outputs\ours_tiny_subs          script model, needed) else (echo   MISSING outputs\ours_tiny_subs        script model, needed & set "MISSING=1")
set "FT="
if exist outputs\it2_1b_lora3_fp16\model.safetensors set "FT=outputs\it2_1b_lora3_fp16"
if exist outputs\it2_1b_lora4_fp16\model.safetensors set "FT=outputs\it2_1b_lora4_fp16"
if defined FT (echo   found  %FT%       our fine-tuned translator) else (echo   missing outputs\it2_1b_lora4_fp16     our fine-tuned translator: IndicTrans2 1B from Hugging Face is used instead)
if exist outputs\ours_byt5_en\model\config.json (echo   found  outputs\ours_byt5_en\model      large script model, optional) else (echo   missing outputs\ours_byt5_en\model    large script model, optional: start the app with --models tiny)
if "%MISSING%"=="1" (
    echo Copy outputs\ours_tiny_subs from the original PC into this project's outputs folder, then run setup.bat again.
    goto :fail
)

echo.
echo === 6/6 Sentiment and emotion models ^(public, about 1 GB, kept in the Hugging Face cache^)
"%VPY%" -c "from huggingface_hub import snapshot_download as d; skip=['*.h5','*.msgpack','*.onnx','onnx/*','*.ot','tf_model*','flax_model*']; [print(' ', d(r, ignore_patterns=skip)) for r in ('cardiffnlp/twitter-roberta-base-sentiment-latest', 'SamLowe/roberta-base-go_emotions')]" || goto :fail

if not defined FT (
    echo.
    echo The base translator IndicTrans2 1B is gated. Accept its terms at https://huggingface.co/ai4bharat/indictrans2-indic-en-1B
    echo then sign in and download it once:
    echo     .venv\Scripts\hf auth login
    echo     .venv\Scripts\hf download ai4bharat/indictrans2-indic-en-1B --exclude "pytorch_model.bin"
    echo and run setup.bat again for the test below.
    goto :done
)

echo.
echo === Test: Manglish to English with the internet switched off for Hugging Face
set HF_HUB_OFFLINE=1
pushd src
"%VPY%" pipeline.py "naale mazha peyyumo" "gaya3 innu 3ssur poyi"
if errorlevel 1 (popd & goto :fail)
popd

:done
echo.
echo Setup finished. Start the app with run_app.bat, then open http://127.0.0.1:7860
endlocal
exit /b 0

:fail
echo.
echo Setup stopped at the step above.
endlocal
exit /b 1
