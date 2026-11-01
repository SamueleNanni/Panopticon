@echo off
rem Daily OSINT V3 run, for Windows Task Scheduler. Output is appended to data\daily.log.
cd /d "%~dp0"
if not exist data mkdir data
echo ===== %date% %time% >> data\daily.log
"C:\Users\86153\AppData\Local\Python\pythoncore-3.14-64\python.exe" -u -m pipeline.daily >> data\daily.log 2>&1
