@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem cmd reads batch files by byte offset; editing run.cmd under a paused window
rem garbles its flow. Run from a private snapshot so open windows stay coherent.
if /i not "%~f0"=="%TEMP%\locator_run_live.cmd" (
    copy /y "%~f0" "%TEMP%\locator_run_live.cmd" >nul
    call "%TEMP%\locator_run_live.cmd"
    exit /b %errorlevel%
)

set "ENGINE=C:\Users\MAAZ MUNAWER\Documents\Qoder\2026-10-06\47b23f59\mid2_work\pdc-openmp-image-processing-review\build-msvc\imgproc.exe"
set "VERIFY=C:\Users\MAAZ MUNAWER\Documents\Qoder\2026-10-06\47b23f59\mid2_work\pdc-openmp-image-processing-review\build-msvc\verify.exe"
set "ROOT=C:\Users\MAAZ MUNAWER\OneDrive - FAST National University\Documents\CS Master File\FYP\locator_engine"

if not exist "%ENGINE%" (
    echo ERROR: imgproc.exe was not found.
    echo Build it first with:
    echo   "C:\Users\MAAZ MUNAWER\Documents\Qoder\2026-10-06\47b23f59\mid2_work\pdc-openmp-image-processing-review\build-msvc\build-windows.cmd"
    pause
    exit /b 1
)

for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"`) do set "TS=%%i"
if "%TS%"=="" set "TS=manual"

cd /d "%ROOT%"

:menu
cls
echo ============================================================
echo  Locator Engine - Manual New Data Tests
echo ============================================================
echo Engine:    %ENGINE%
echo Workspace: %ROOT%
echo Threads:   4
echo Build:   2026-12-02-r3 (if you do not see this line, close this window and reopen run.cmd)
echo.
echo  1  Gray one page
echo  2  Extract horizontal rules
echo  3  Extract vertical rules
echo  4  Crop one page using boxes JSON
echo  5  Warp one page and crop boxes
echo  6  Compare sequential vs OpenMP
echo  7  Batch process a pages folder
echo  8  Compare two images
echo  0  Exit
echo.

set "CHOICE="
set /p "CHOICE=Choose an option: "

if "%CHOICE%"=="1" goto gray_one
if "%CHOICE%"=="2" goto hlines_one
if "%CHOICE%"=="3" goto vlines_one
if "%CHOICE%"=="4" goto crop_one
if "%CHOICE%"=="5" goto warp_crop_one
if "%CHOICE%"=="6" goto compare_one
if "%CHOICE%"=="7" goto batch_dir
if "%CHOICE%"=="8" goto verify_two
if "%CHOICE%"=="0" goto end
goto menu

:gray_one
set "PAGE="
set /p "PAGE=Page image path: "
call :strip PAGE
if not exist "%PAGE%" goto missing_page

set "OUT=%ROOT%\outputs\%TS%_gray.png"
echo Output: %OUT%
"%ENGINE%" --mode omp --threads 4 --ops gray "%PAGE%" "%OUT%"
pause
goto menu

:hlines_one
set "PAGE="
set /p "PAGE=Page image path: "
call :strip PAGE
if not exist "%PAGE%" goto missing_page

set "LEN="
set /p "LEN=Horizontal rule length [35]: "
if "%LEN%"=="" set "LEN=35"
call :strip LEN

set "OUT=%ROOT%\outputs\%TS%_hlines_len%LEN%.png"
echo Output: %OUT%
"%ENGINE%" --mode omp --threads 4 --ops gray,morph_h:len=%LEN% "%PAGE%" "%OUT%"
pause
goto menu

:vlines_one
set "PAGE="
set /p "PAGE=Page image path: "
call :strip PAGE
if not exist "%PAGE%" goto missing_page

set "LEN="
set /p "LEN=Vertical rule length [55]: "
if "%LEN%"=="" set "LEN=55"
call :strip LEN

set "OUT=%ROOT%\outputs\%TS%_vlines_len%LEN%.png"
echo Output: %OUT%
"%ENGINE%" --mode omp --threads 4 --ops gray,morph_v:len=%LEN% "%PAGE%" "%OUT%"
pause
goto menu

:crop_one
set "PAGE="
set /p "PAGE=Page image path (full path or file name): "
call :strip PAGE
call :resolve_page "%PAGE%"
if errorlevel 1 goto missing_page

set "BOXES="
set /p "BOXES=Boxes JSON path (full path or file name): "
call :strip BOXES
call :resolve_boxes "%BOXES%"
if errorlevel 1 (
    echo ERROR: Boxes JSON not found: "%BOXES%"
    pause
    goto menu
)

set "OUTDIR=%ROOT%\outputs\%TS%_crops"
set "TMP="
set /p "TMP=Output crop directory [Enter for default]: "
call :strip TMP
if not "%TMP%"=="" set "OUTDIR=%TMP%"

set "VF="
set /p "VF=Top margin fraction [0.5]: "
if "%VF%"=="" set "VF=0.5"
call :strip VF

set "VC="
set /p "VC=Top margin cap in pixels [80]: "
if "%VC%"=="" set "VC=80"
call :strip VC

set "HP="
set /p "HP=Left margin in pixels [50]: "
if "%HP%"=="" set "HP=50"
call :strip HP

if not exist "%OUTDIR%" mkdir "%OUTDIR%"
set "PROCESSED=%OUTDIR%\processed_page.png"

echo Output directory: %OUTDIR%
echo Processed page:   %PROCESSED%
"%ENGINE%" --mode omp --threads 4 --compare --ops gray ^
  --crop-boxes "%BOXES%" ^
  --crop-out "%OUTDIR%" ^
  --crop-vert-frac %VF% --crop-vert-cap %VC% --crop-horiz-pad %HP% ^
  "%PAGE%" "%PROCESSED%"

pause
goto menu

:warp_crop_one
set "PAGE="
set /p "PAGE=Page image path (full path or file name): "
call :strip PAGE
call :resolve_page "%PAGE%"
if errorlevel 1 goto missing_page

set "H="
set /p "H=Homography file path: "
call :strip H
if not exist "%H%" (
    echo ERROR: Homography file not found: "%H%"
    pause
    goto menu
)

set "BOXES="
set /p "BOXES=Boxes JSON path (full path or file name): "
call :strip BOXES
call :resolve_boxes "%BOXES%"
if errorlevel 1 (
    echo ERROR: Boxes JSON not found: "%BOXES%"
    pause
    goto menu
)

set "OUTDIR=%ROOT%\outputs\%TS%_warp_crops"
set "TMP="
set /p "TMP=Output crop directory [Enter for default]: "
call :strip TMP
if not "%TMP%"=="" set "OUTDIR=%TMP%"

if not exist "%OUTDIR%" mkdir "%OUTDIR%"
set "PROCESSED=%OUTDIR%\processed_page.png"

echo Output directory: %OUTDIR%
echo Processed page:   %PROCESSED%
"%ENGINE%" --mode omp --threads 4 --compare --warp "%H%" --ops gray ^
  --crop-boxes "%BOXES%" ^
  --crop-out "%OUTDIR%" ^
  "%PAGE%" "%PROCESSED%"

pause
goto menu

:compare_one
set "PAGE="
set /p "PAGE=Page image path: "
call :strip PAGE
if not exist "%PAGE%" goto missing_page

echo.
echo  1  gray
echo  2  gray,morph_h:len=35
echo  3  gray,morph_v:len=55
echo  4  custom
set "OPS="
set /p "OPS=Choose operation [2]: "
if "%OPS%"=="" set "OPS=2"
if "%OPS%"=="1" set "OPS=gray"
if "%OPS%"=="2" set "OPS=gray,morph_h:len=35"
if "%OPS%"=="3" set "OPS=gray,morph_v:len=55"
if "%OPS%"=="4" (
    set /p "OPS=Enter operation string: "
    call :strip OPS
)

set "OUT=%ROOT%\outputs\%TS%_compare.png"
echo Output: %OUT%
"%ENGINE%" --mode omp --threads 4 --compare --ops "%OPS%" "%PAGE%" "%OUT%"
pause
goto menu

:batch_dir
set "IN="
set /p "IN=Input page directory: "
call :strip IN
if not exist "%IN%\" (
    echo ERROR: Directory not found: "%IN%"
    pause
    goto menu
)

set "OUT=%ROOT%\outputs\%TS%_batch"
set "TMP="
set /p "TMP=Output directory [Enter for default]: "
call :strip TMP
if not "%TMP%"=="" set "OUT=%TMP%"

echo.
echo  1  gray
echo  2  gray,morph_h:len=35
echo  3  gray,morph_v:len=55
echo  4  custom
set "OPS="
set /p "OPS=Choose operation [2]: "
if "%OPS%"=="" set "OPS=2"
if "%OPS%"=="1" set "OPS=gray"
if "%OPS%"=="2" set "OPS=gray,morph_h:len=35"
if "%OPS%"=="3" set "OPS=gray,morph_v:len=55"
if "%OPS%"=="4" (
    set /p "OPS=Enter operation string: "
    call :strip OPS
)

if not exist "%OUT%" mkdir "%OUT%"
echo Output: %OUT%
"%ENGINE%" --mode omp --threads 4 --batch-mode inner --ops "%OPS%" "%IN%" "%OUT%"
pause
goto menu

:verify_two
set "A="
set /p "A=First image: "
call :strip A

set "B="
set /p "B=Second image: "
call :strip B

if not exist "%A%" goto missing_image
if not exist "%B%" goto missing_image

set "TOL="
set /p "TOL=Tolerance 0..255 [0]: "
if "%TOL%"=="" set "TOL=0"
call :strip TOL

set "DIFF="
set /p "DIFF=Diff image path [Enter to skip]: "
call :strip DIFF

if "%DIFF%"=="" (
    "%VERIFY%" "%A%" "%B%" --tolerance %TOL%
) else (
    "%VERIFY%" "%A%" "%B%" --tolerance %TOL% --diff "%DIFF%"
)

pause
goto menu

:missing_page
echo ERROR: Page image not found. Received: [%PAGE%]
echo Paste the full path (quotes optional) or just the file name if it lives under pages\ or data\.
pause
goto menu

:missing_image
echo ERROR: Image file not found.
pause
goto menu

:strip
if "%~1"=="" exit /b 0
setlocal EnableDelayedExpansion
set "_value=!%~1!"
set "_value=!_value:"=!"
:strip_lead
if "!_value:~0,1!"==" " ( set "_value=!_value:~1!" & goto strip_lead )
:strip_trail
if "!_value:~-1!"==" " ( set "_value=!_value:~0,-1!" & goto strip_trail )
endlocal & set "%~1=%_value%"
exit /b 0

:resolve_page
set "_p=%~1"
if "!_p!"=="" exit /b 1
if exist "!_p!" ( set "PAGE=!_p!" & exit /b 0 )
if exist "%ROOT%\!_p!" ( set "PAGE=%ROOT%\!_p!" & exit /b 0 )
if exist "%ROOT%\pages\!_p!" ( set "PAGE=%ROOT%\pages\!_p!" & exit /b 0 )
set "_found="
for /f "delims=" %%f in ('where /r "%ROOT%\pages" "!_p!" 2^>nul') do if not defined _found set "_found=%%f"
if not defined _found for /f "delims=" %%f in ('where /r "%ROOT%\..\data" "!_p!" 2^>nul') do if not defined _found set "_found=%%f"
if defined _found ( set "PAGE=!_found!" & echo Resolved page: !PAGE! & exit /b 0 )
exit /b 1

:resolve_boxes
set "_b=%~1"
if "!_b!"=="" exit /b 1
if exist "!_b!" ( set "BOXES=!_b!" & exit /b 0 )
if exist "%ROOT%\!_b!" ( set "BOXES=%ROOT%\!_b!" & exit /b 0 )
if exist "%ROOT%\pages\!_b!" ( set "BOXES=%ROOT%\pages\!_b!" & exit /b 0 )
exit /b 1

:end
exit /b 0
