// -----------------------------------------------------------------------------
// systolic_array.sv - Parameterized N x N weight-stationary PE mesh
//
//   PE(k, n) holds weight B[k][n].
//   Row k receives activation column k of A (already skewed by k cycles) on
//   its west edge; activations move east one PE per cycle.
//   Partial sums enter column n at the top as 0 and move south one PE per
//   cycle, so the south edge of column n produces
//        C[m][n] = sum_k A[m][k] * B[k][n]
//   N + n cycles after A[m][0] entered row 0.
//
// Flattened ports (Icarus/Verilator friendly):
//   act_in   [N*DATA_W]  lane k = row k west input
//   w_in     [N*DATA_W]  lane n = column n weight shift input (top)
//   psum_out [N*ACC_W]   lane n = column n south output
// -----------------------------------------------------------------------------
module systolic_array #(
    parameter int N      = 4,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  load_weight,
    input  logic                  load_bank,
    input  logic [N*DATA_W-1:0]   w_in,
    input  logic [N*DATA_W-1:0]   act_in,
    input  logic [N-1:0]          act_bank_in,
    output logic [N*ACC_W-1:0]    psum_out
);

    // Interconnect. Index [row][col]; act/bank use col N as the east edge,
    // psum/weight use row N as the south edge.
    logic signed [DATA_W-1:0] act_h  [N][N+1];
    logic                     bank_h [N][N+1];
    logic signed [ACC_W-1:0]  psum_v [N+1][N];
    logic signed [DATA_W-1:0] wgt_v  [N+1][N];

    genvar r, c;
    generate
        for (r = 0; r < N; r++) begin : g_west
            assign act_h[r][0]  = act_in[r*DATA_W +: DATA_W];
            assign bank_h[r][0] = act_bank_in[r];
        end
        for (c = 0; c < N; c++) begin : g_north_south
            assign psum_v[0][c]               = '0;
            assign wgt_v[0][c]                = w_in[c*DATA_W +: DATA_W];
            assign psum_out[c*ACC_W +: ACC_W] = psum_v[N][c];
        end

        for (r = 0; r < N; r++) begin : g_row
            for (c = 0; c < N; c++) begin : g_col
                pe #(.DATA_W(DATA_W), .ACC_W(ACC_W)) u_pe (
                    .clk         (clk),
                    .rst_n       (rst_n),
                    .load_weight (load_weight),
                    .load_bank   (load_bank),
                    .weight_in   (wgt_v[r][c]),
                    .weight_out  (wgt_v[r+1][c]),
                    .act_in      (act_h[r][c]),
                    .act_bank_in (bank_h[r][c]),
                    .act_out     (act_h[r][c+1]),
                    .act_bank_out(bank_h[r][c+1]),
                    .psum_in     (psum_v[r][c]),
                    .psum_out    (psum_v[r+1][c])
                );
            end
        end
    endgenerate

endmodule
