@echo off
setlocal DisableDelayedExpansion
"%~dp0..\runtime\node.exe" "%~dp0..\launch.mjs" %*
exit /b %errorlevel%
