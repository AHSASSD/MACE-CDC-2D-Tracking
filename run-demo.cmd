@echo off
setlocal
for /d %%D in ("%~dp0*") do if exist "%%~fD\tracking-20261207\run-demo.cmd" set "runtime=%%~fD\tracking-20261207\run-demo.cmd"
if not defined runtime exit /b 1
call "%runtime%"
exit /b %errorlevel%
