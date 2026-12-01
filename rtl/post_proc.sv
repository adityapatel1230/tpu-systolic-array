// -----------------------------------------------------------------------------
// post_proc.sv - Fused ReLU + power-of-two requantization (INT32 -> INT8)
//
//   1. optional ReLU            : x = max(x, 0)
//   2. arithmetic right shift   : x = x >>> shift_amt   (scale by 2^-shift)
//   3. saturate to signed INT8  : clamp to [-128, +127]
//
// With ReLU enabled the result is in [0, 127]. Purely combinational.
// -----------------------------------------------------------------------------
module post_proc #(
    parameter int ACC_W  = 32,
    parameter int DATA_W = 8
) (
    input  logic signed [ACC_W-1:0]  psum_in,
    input  logic [4:0]               shift_amt,
    input  logic                     relu_en,
    output logic signed [DATA_W-1:0] act_out
);

    localparam logic signed [ACC_W-1:0] QMAX =  (1 <<< (DATA_W-1)) - 1;   // +127
    localparam logic signed [ACC_W-1:0] QMIN = -(1 <<< (DATA_W-1));       // -128

    logic signed [ACC_W-1:0] relu_val;
    logic signed [ACC_W-1:0] scaled_val;

    assign relu_val   = (relu_en && psum_in < 0) ? '0 : psum_in;
    assign scaled_val = relu_val >>> shift_amt;
    assign act_out    = (scaled_val > QMAX) ? QMAX[DATA_W-1:0] :
                        (scaled_val < QMIN) ? QMIN[DATA_W-1:0] :
                                              scaled_val[DATA_W-1:0];

endmodule
