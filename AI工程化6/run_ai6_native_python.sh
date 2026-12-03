#!/bin/bash
# Use the existing PyTorch filesystem on nodes where Pyxis cannot start.
set -euo pipefail
image_root="$(dirname "$PWD")/enroot_training/pyxis_ai7_nvme_clean_20261118"
libs=$(grep -h '^/' "$image_root"/etc/ld.so.conf.d/*.conf | sort -u | while read -r path; do
    printf '%s:' "$image_root$path"
done)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONHOME="$image_root/usr"
export PYTHONPATH="$image_root/usr/local/lib/python3.10/dist-packages:$HOME/.local/lib/python3.10/site-packages"
exec "$image_root/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2" --library-path "${libs}/usr/lib64:/usr/lib/x86_64-linux-gnu" \
    "$image_root/usr/bin/python3.10" "$@"
