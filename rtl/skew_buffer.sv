// -----------------------------------------------------------------------------
// skew_buffer.sv - Per-lane staggered delay lines
//
//   REVERSE = 0 : lane i is delayed by i cycles        (input skew)
//   REVERSE = 1 : lane i is delayed by LANES-1-i cycles (output de-skew)
//
// Used on the west edge to turn a row vector into the diagonal wavefront the
// systolic array needs, and on the south edge to re-align the column outputs
// (which emerge one cycle apart) back into a single row vector.
// -----------------------------------------------------------------------------
module skew_buffer #(
    parameter int LANES   = 4,
    parameter int WIDTH   = 8,
    parameter bit REVERSE = 1'b0
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic [LANES*WIDTH-1:0] din,
    output logic [LANES*WIDTH-1:0] dout
);

    genvar i;
    generate
        for (i = 0; i < LANES; i++) begin : g_lane
            localparam int DEPTH = REVERSE ? (LANES - 1 - i) : i;
            if (DEPTH == 0) begin : g_pass
                assign dout[i*WIDTH +: WIDTH] = din[i*WIDTH +: WIDTH];
            end else begin : g_dly
                logic [WIDTH-1:0] stage [DEPTH];
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        for (int s = 0; s < DEPTH; s++) stage[s] <= '0;
                    end else begin
                        stage[0] <= din[i*WIDTH +: WIDTH];
                        for (int s = 1; s < DEPTH; s++) stage[s] <= stage[s-1];
                    end
                end
                assign dout[i*WIDTH +: WIDTH] = stage[DEPTH-1];
            end
        end
    endgenerate

endmodule
