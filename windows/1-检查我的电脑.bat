@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Digital Human - Check

if not exist "%~dp0runtime\python\python.exe" goto NOENV

"%~dp0runtime\python\python.exe" "%~dp0tools\check.py"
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

:END
