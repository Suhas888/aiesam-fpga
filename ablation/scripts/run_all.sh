#!/bin/bash
V=/c/AMDDesignTools/2025.2/Vivado/bin/vivado.bat
for g in 4 16; do for v in exact nogate aiesam; do
  echo "=== $v $g $(date +%T)"
  cmd //c "$V -mode batch -nojournal -log log_${v}_${g}.txt -source flow.tcl -tclargs $v $g" > /dev/null 2>&1
  while tasklist 2>/dev/null | grep -qi "vivado.exe"; do sleep 20; done
  ls run_${v}_${g}/ 2>/dev/null | tr '\n' ' '; echo
done; done
echo ALLDONE
