@echo off
rem Budgie 2 distillation teacher on this PC: Qwen4-35B-A3B Q4 (llama.cpp), the repo's own teacher server on port 8080.
rem It restarts the server when it exits. Lines about online / ready / offline go to the training machine, into
rem \\192.168.0.10\home\ai\budgie2-teachers\pc50.log . Stop: Ctrl-C, then answer N. Or just close the window.
setlocal EnableExtensions
title Budgie2 KD teacher (Qwen4) port 8080

rem ---- settings ------------------------------------------------------------------------------------------------------
set "PYTHON=python"
set "LLAMA_DIR=D:\llama.cpp-1.1.1\build\bin\Release"
set "MODEL_DIR=D:\budgie2-kd\qwen4"
set "PORT=8080"
rem N_CPU_MOE: experts of the first N layers stay in RAM. 24 fits a 16 GB GPU. Out of GPU memory: raise it (99 = all).
set "N_CPU_MOE=24"
set "SHARE=\\192.168.0.10\home"
rem --------------------------------------------------------------------------------------------------------------------

set "BUNDLE=%SHARE%\budgie2-teacher-bundle"
set "NOTES=%SHARE%\ai\budgie2-teachers\pc50.log"
set "SRC=%SHARE%\models\qwen4-35b-a3b"
set "G1=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
set "G2=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"

:wait_share
if exist "%BUNDLE%\kd\teacher_server.py" goto share_ok
echo Waiting for %SHARE% . First time: open it once in Explorer and save the password for user hugo.
ping -n 11 127.0.0.1 >nul
goto wait_share

:share_ok
echo %DATE% %TIME% online: %COMPUTERNAME% started the teacher script >>"%NOTES%"
if not exist "%LLAMA_DIR%\llama.dll" goto no_llama
"%PYTHON%" -c "import numpy, torch, transformers"
if errorlevel 1 goto no_python

rem The model is copied to a local disk once (about 43 GB). Later starts only compare size and date.
rem The second part comes from the q8ple folder, NOT the 11 GB file of the same name next to the first part.
echo Checking the local copy of the model in %MODEL_DIR% . The first copy takes a while.
robocopy "%SRC%" "%MODEL_DIR%" "%G1%" /R:3 /W:10 /NP /NJH /NJS /NDL
if errorlevel 8 goto copy_failed
robocopy "%SRC%\q8ple" "%MODEL_DIR%" "%G2%" /R:3 /W:10 /NP /NJH /NJS /NDL
if errorlevel 8 goto copy_failed

set "PYTHONDONTWRITEBYTECODE=1"
set "KMP_DUPLICATE_LIB_OK=TRUE"

:run
rem The key is read from the training machine each time and never stored on this PC.
set "BUDGIE2_KD_AUTHKEY="
for /f "delims=" %%k in ('type "%SHARE%\.budgie2_kd_key"') do set "BUDGIE2_KD_AUTHKEY=%%k"
if not defined BUDGIE2_KD_AUTHKEY goto no_key
echo %DATE% %TIME% starting: loading the model >>"%NOTES%"
"%PYTHON%" -u "%BUNDLE%\kd\teacher_server.py" serve --backend llamacpp --lib "%LLAMA_DIR%\llama.dll" --gguf "%MODEL_DIR%\%G1%" --n-cpu-moe %N_CPU_MOE% --n-ctx 4096 --n-batch 2048 --host 0.0.0.0 --port %PORT% --event-file "%NOTES%"
set "RC=%ERRORLEVEL%"
set "BUDGIE2_KD_AUTHKEY="
echo %DATE% %TIME% offline: server exited with code %RC% >>"%NOTES%"
echo Server stopped with code %RC%. Restarting in 30 s. Close this window to stop.
ping -n 31 127.0.0.1 >nul
goto run

:no_llama
echo llama.dll not found in %LLAMA_DIR% . Set LLAMA_DIR at the top of this file.
echo %DATE% %TIME% offline: llama.dll not found >>"%NOTES%"
goto stop
:no_python
echo Python or a package is missing. Run:  %PYTHON% -m pip install numpy torch transformers
echo %DATE% %TIME% offline: python packages missing >>"%NOTES%"
goto stop
:copy_failed
echo Copying the model failed. Check the free space for %MODEL_DIR% , it needs about 44 GB.
echo %DATE% %TIME% offline: model copy failed >>"%NOTES%"
goto stop
:no_key
echo Cannot read %SHARE%\.budgie2_kd_key
echo %DATE% %TIME% offline: cannot read the key file >>"%NOTES%"
:stop
pause
exit /b 1
