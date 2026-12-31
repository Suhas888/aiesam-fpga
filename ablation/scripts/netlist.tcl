# usage: -tclargs <variant>  : write SDF-annotated timesim netlist of the routed 4x4 tile
set d run_[lindex $argv 0]_4
open_checkpoint $d/routed.dcp
write_verilog -force -mode timesim -sdf_anno true -sdf_file netlist.sdf $d/netlist.v
write_sdf -force -mode timesim $d/netlist.sdf
