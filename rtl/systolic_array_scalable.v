`timescale 1ns / 1ps
////////////////////////////////////////////////////////////////////////////////
// Module      : systolic_array_scalable
// Description : Parameterized N x N Output-Stationary Systolic Array Grid
//               built using proposed AIESAM8 approximate MAC units (mac_unit_3x3).
//
// Default GRID_SIZE = 16 (gives 256 PEs, matching the reference paper hardware).
////////////////////////////////////////////////////////////////////////////////

module systolic_array_scalable #(
    parameter integer GRID_SIZE = 16
)(
    input  wire                               clk,
    input  wire                               reset,
    input  wire                               clear,   // Synchronous clear accumulators to 0
    input  wire                               mac_en,  // Global accumulation enable step

    // Packed 1D input vectors for A (columns) and B (rows)
    input  wire [GRID_SIZE*8-1:0]             col_a,   // GRID_SIZE elements of 8-bit A
    input  wire [GRID_SIZE*8-1:0]             row_b,   // GRID_SIZE elements of 8-bit B

    // Packed 1D output matrix C (GRID_SIZE x GRID_SIZE elements of 24-bit accumulators)
    output wire [GRID_SIZE*GRID_SIZE*24-1:0]  mat_c
);

    genvar i, j;
    generate
        for (i = 0; i < GRID_SIZE; i = i + 1) begin : gen_row
            for (j = 0; j < GRID_SIZE; j = j + 1) begin : gen_col
                mac_unit_3x3 pe_inst (
                    .clk   (clk),
                    .reset (reset),
                    .clear (clear),
                    .mac_en(mac_en),
                    .a     (col_a[i*8 +: 8]),
                    .b     (row_b[j*8 +: 8]),
                    .result(mat_c[(i*GRID_SIZE + j)*24 +: 24])
                );
            end
        end
    endgenerate

endmodule
