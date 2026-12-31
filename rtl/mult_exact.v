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


// Ablation: exact 8x8 unsigned multiplier (same interface)
module AIESAM8(input wire [7:0] A, input wire [7:0] B, output wire [15:0] P);
    assign P = A * B;
endmodule
