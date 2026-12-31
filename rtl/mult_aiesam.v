`timescale 1ns / 1ps
////////////////////////////////////////////////////////////////////////////////
// Module      : mac_unit_3x3
// Description : 8-bit unsigned Multiply-Accumulate unit using proposed AIESAM8.
////////////////////////////////////////////////////////////////////////////////

module mac_unit_3x3 (
    input  wire        clk,
    input  wire        reset,    // Asynchronous active-high reset
    input  wire        clear,    // Synchronous clear (result <= 0)
    input  wire        mac_en,   // Enable accumulation
    input  wire [7:0]  a,        // Multiplicand (unsigned 8-bit)
    input  wire [7:0]  b,        // Multiplier   (unsigned 8-bit)
    output reg  [23:0] result    // Accumulated result (24-bit unsigned)
);

    wire [15:0] product;

    // Instantiate Proposed AIESAM Approximate Multiplier
    AIESAM8 u_aiesam (
        .A(a),
        .B(b),
        .P(product)
    );

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            result <= 24'd0;
        end else if (clear) begin
            result <= 24'd0;
        end else if (mac_en) begin
            result <= result + product;
        end
    end

endmodule


// =============================================================================
// Proposed AIESAM8: Adaptive Importance-Encoded Segmentation Approximate Multiplier
// =============================================================================
module AIESAM8(
    input  wire [7:0]  A,
    input  wire [7:0]  B,
    output reg  [15:0] P
);

    wire high_imp;
    assign high_imp = (A[7] | A[6] | B[7] | B[6]);

    wire [3:0] AH = A[7:4];
    wire [3:0] AL = A[3:0];

    wire [3:0] BH = B[7:4];
    wire [3:0] BL = B[3:0];

    wire [7:0] exact_high;
    wire [7:0] approx_low;

    assign exact_high = AH * BH;
    assign approx_low = (AH * BL) + (AL * BH);

    always @(*) begin
        if (high_imp) begin
            P = (exact_high << 8) + (approx_low << 4);
        end else begin
            P = (approx_low << 4);
        end
    end

endmodule


