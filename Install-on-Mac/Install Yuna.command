#!/bin/bash
# Double-click me to install Yuna on this Mac. (A Terminal window opens and shows each step.)
cd "$(dirname "$0")" || exit 1
bash ./install.sh
status=$?
echo
if [ $status -ne 0 ]; then echo "The installer stopped (see the message above). You can run it again; finished parts are kept."; fi
read -n 1 -s -r -p "Press any key to close this window."
echo
exit $status
