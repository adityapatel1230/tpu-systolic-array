// -----------------------------------------------------------------------------
// pe.sv - Weight-stationary INT8 multiply-accumulate Processing Element
//
//   psum_out <= psum_in + act_in * W[act_bank_in]      (INT8 x INT8 -> INT32)
//   act_out  <= act_in                                 (forward right)
//
// Double-buffered weights: two weight banks per PE. Weights are shifted down a
// column into bank `load_bank` (weight_in from the PE above, weight_out to the
// PE below) while the array keeps computing out of the other bank. Every
// activation carries a 1-bit bank tag (act_bank) that travels with it through
// the row, so a new weight tile takes effect exactly on the diagonal wavefront
// of the first activation that uses it - no global swap, no pipeline bubble.
// -----------------------------------------------------------------------------
module pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,
    // weight shift chain (vertical)
    input  logic                     load_weight,
    input  logic                     load_bank,
    input  logic signed [DATA_W-1:0] weight_in,
    output logic signed [DATA_W-1:0] weight_out,
    // activation path (horizontal)
    input  logic signed [DATA_W-1:0] act_in,
    input  logic                     act_bank_in,
    output logic signed [DATA_W-1:0] act_out,
    output logic                     act_bank_out,
    // partial-sum path (vertical)
    input  logic signed [ACC_W-1:0]  psum_in,
    output logic signed [ACC_W-1:0]  psum_out
);

    logic signed [DATA_W-1:0]   weight_b0, weight_b1;
    logic signed [DATA_W-1:0]   weight_sel;
    logic signed [2*DATA_W-1:0] mult_res;
    logic signed [ACC_W-1:0]    mult_ext;

    assign weight_out = load_bank ? weight_b1 : weight_b0;
    assign weight_sel = act_bank_in ? weight_b1 : weight_b0;
    assign mult_res   = act_in * weight_sel;
    // explicit sign extension of the 16-bit product to the accumulator width
    assign mult_ext   = {{(ACC_W-2*DATA_W){mult_res[2*DATA_W-1]}}, mult_res};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_b0    <= '0;
            weight_b1    <= '0;
            act_out      <= '0;
            act_bank_out <= 1'b0;
            psum_out     <= '0;
        end else begin
            if (load_weight) begin
                if (load_bank) weight_b1 <= weight_in;
                else           weight_b0 <= weight_in;
            end
            act_out      <= act_in;
            act_bank_out <= act_bank_in;
            psum_out     <= psum_in + mult_ext;
        end
    end

endmodule
