# usage: vivado -mode batch -source flow.tcl -tclargs <variant> <grid>
set v [lindex $argv 0]; set g [lindex $argv 1]; set d run_${v}_${g}
file mkdir $d
read_verilog mult_${v}.v systolic_array_scalable.v
synth_design -top systolic_array_scalable -part xczu7ev-ffvc1156-2-e -mode out_of_context -generic GRID_SIZE=$g
create_clock -period 3.125 -name clk -waveform {0.000 1.5625} [get_ports clk]
opt_design
place_design
phys_opt_design
route_design
report_utilization    -file $d/util.rpt
report_timing_summary -file $d/timing.rpt
report_power          -file $d/power_vectorless.rpt
write_checkpoint -force $d/routed.dcp
if {$g == 4} {
  write_verilog -force -mode timesim -sdf_anno true $d/netlist_timesim.v
  write_sdf -force $d/netlist.sdf
}
