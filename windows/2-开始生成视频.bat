@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Digital Human - Generate

if not exist "%~dp0runtime\python\python.exe" goto NOENV
if not exist "%~dp0MuseTalk-main\models\musetalkV15\unet.pth" goto NOMODEL

"%~dp0runtime\python\python.exe" "%~dp0tools\make.py"
goto END

:NOENV
echo.
echo  ============================================================
echo   [ERROR] runtime\python is missing.
echo   You probably opened this inside the zip file.
echo   Please EXTRACT the whole folder to your disk first,
echo   then double-click this file again.
echo  ============================================================
echo.
pause
goto END

:NOMODEL
echo.
echo  ============================================================
echo   [ERROR] Model files are missing (models\musetalkV15).
echo   The package was not fully extracted. Re-extract everything.
echo  ============================================================
echo.
pause

:END
