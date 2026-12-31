`timescale 1ns / 1ps
// Drives a 4x4 AIESAM tile with real BoT Q x K^T operands (one 64-bit line per clock).
module tb;
  reg clk = 0, reset = 1, clear = 0, mac_en = 0;
  reg [31:0] col_a = 0, row_b = 0;
  wire [4*4*24-1:0] mat_c;
  reg [63:0] mem [0:4095];
  integer i;
  systolic_array_scalable dut (.clk(clk), .reset(reset), .clear(clear), .mac_en(mac_en),
                               .col_a(col_a), .row_b(row_b), .mat_c(mat_c));
  always #1.5625 clk = ~clk;
  initial begin
    $readmemh("trace.hex", mem);
    #20 reset = 0;
    @(negedge clk);
    for (i = 0; i < 4096; i = i + 1) begin
      col_a = mem[i][63:32]; row_b = mem[i][31:0];
      mac_en = 1; clear = (i % 64 == 0);       // new output tile every K = 64 cycles
      @(negedge clk);
    end
    $finish;
  end
endmodule
