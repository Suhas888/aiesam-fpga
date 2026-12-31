# usage: -tclargs <variant> <enc>
set v [lindex $argv 0]; set e [lindex $argv 1]; set d run_${v}_4
open_checkpoint $d/routed.dcp
read_saif -strip_path tb/dut $d/sim_${e}_fix.saif
report_power -file $d/power_saif_${e}_fix.rpt
