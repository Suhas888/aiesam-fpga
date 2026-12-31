#!/bin/bash
B=/c/AMDDesignTools/2025.2/Vivado/bin
for v in exact nogate aiesam; do for e in offset signmag; do
  cmd //c "$B/vivado.bat -mode batch -nojournal -log log_pwfix_${v}_$e.txt -source saifpower.tcl -tclargs $v $e" >/dev/null 2>&1
  while tasklist 2>/dev/null | grep -qi "vivado.exe"; do sleep 5; done
  f=run_${v}_4/power_saif_${e}_fix.rpt
  echo "$v $e dyn=$(grep -m1 'Dynamic (W)' $f | awk -F'|' '{print $3}' | tr -d ' ') total=$(grep -m1 'Total On-Chip Power' $f | awk -F'|' '{print $3}' | tr -d ' ') matched=$(grep -m1 'Nets Matched' $f | awk -F'|' '{print $3}' | tr -s ' ')"
done; done
