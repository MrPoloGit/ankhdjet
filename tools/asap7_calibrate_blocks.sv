// Plain blocks behind the estimator's generic periphery constants. Each one is
// the textbook form of its function, synthesized on its own by
// tools/asap7_calibrate.py.

// An accumulator that adds, subtracts or skips the activation.
module cal_ternary_lane #(parameter int ACT_W = 8, parameter int ACC_W = 20) (
    input  logic                     clk,
    input  logic                     clr,
    input  logic                     en,
    input  logic                     nz,
    input  logic                     neg,
    input  logic signed [ACT_W-1:0]  a,
    output logic signed [ACC_W-1:0]  acc
);
    always_ff @(posedge clk)
        if (clr) acc <= '0;
        else if (en && nz) acc <= neg ? acc - a : acc + a;
endmodule

// A multiply-accumulate on signed integers.
module cal_mac_lane #(parameter int WEIGHT_W = 4, parameter int ACT_W = 8, parameter int ACC_W = 25) (
    input  logic                        clk,
    input  logic                        clr,
    input  logic                        en,
    input  logic signed [WEIGHT_W-1:0]  w,
    input  logic signed [ACT_W-1:0]     a,
    output logic signed [ACC_W-1:0]     acc
);
    logic signed [WEIGHT_W+ACT_W-1:0] p;
    assign p = w * a;
    always_ff @(posedge clk)
        if (clr) acc <= '0;
        else if (en) acc <= acc + p;
endmodule

// A row decoder, binary address to one-hot wordlines.
module cal_row_decoder #(parameter int ROWS = 256) (
    input  logic                     en,
    input  logic [$clog2(ROWS)-1:0]  row,
    output logic [ROWS-1:0]          wl
);
    always_comb begin
        wl = '0;
        if (en) wl[row] = 1'b1;
    end
endmodule

// One sense path's column mux, M bitlines to one.
module cal_column_mux #(parameter int M = 32) (
    input  logic [M-1:0]          bl,
    input  logic [$clog2(M)-1:0]  sel,
    output logic                  q
);
    assign q = bl[sel];
endmodule
