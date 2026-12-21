#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ -x .venv/bin/python ]; then py=.venv/bin/python
elif [ -x /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 ]; then py=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
else py=python3; fi
"$py" src/live_demo.py "$@" || { echo "Check README.md or play CV3_Demo.mp4"; read -r; exit 1; }
