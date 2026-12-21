#!/bin/bash
cd "$(dirname "$0")" || exit 1
bash Camera.command --source samples/practice_video.mp4 --bg-first "$@"
