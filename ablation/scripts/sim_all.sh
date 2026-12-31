#!/bin/bash
B=/c/AMDDesignTools/2025.2/Vivado/bin
GLBL="C:/AMDDesignTools/2025.2/Vivado/data/verilog/src/glbl.v"
waitv(){ while tasklist 2>/dev/null | grep -qi "vivado.exe\|xsimk.exe\|xelab"; do sleep 10; done; }
for v in exact nogate aiesam; do
  cmd //c "$B/vivado.bat -mode batch -nojournal -log log_nl_$v.txt -source netlist.tcl -tclargs $v" >/dev/null 2>&1; waitv
  for e in offset signmag; do
    d=run_${v}_4; w=$d/sim_$e; rm -rf $w; mkdir -p $w
    cp $d/netlist.v $d/netlist.sdf $w/; cp trace_$e.hex $w/trace.hex; cp tb_tile.v $w/; cp "$GLBL" $w/glbl.v
    printf 'open_saif sim.saif\nlog_saif [get_objects -r /tb/dut/*]\nrun all\nclose_saif\nquit\n' > $w/saif.tcl
    ( cd $w && cmd //c "$B/xvlog.bat netlist.v tb_tile.v glbl.v" > xvlog.log 2>&1; waitv
      cmd //c "$B/xelab.bat -debug typical -L simprims_ver -L secureip -transport_int_delays -pulse_r 0 -pulse_int_r 0 tb glbl -s snap" > xelab.log 2>&1; waitv
      cmd //c "$B/xsim.bat snap -tclbatch saif.tcl" > xsim.log 2>&1; waitv )
    cp $w/sim.saif $d/sim_$e.saif 2>/dev/null
    cmd //c "$B/vivado.bat -mode batch -nojournal -log log_pw_${v}_$e.txt -source saifpower.tcl -tclargs $v $e" >/dev/null 2>&1; waitv
    echo "$v $e: $(ls -la $d/power_saif_$e.rpt 2>&1 | awk '{print $5}')"
  done
done
echo SIMDONE
