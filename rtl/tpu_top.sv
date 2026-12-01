// -----------------------------------------------------------------------------
// tpu_top.sv - TPU systolic-array subsystem
//
//   host --> [weight scratchpad] --+--> N x N weight-stationary array --+
//   host --> [act scratchpad] --> [west skew] --^                      |
//                                                                      v
//          [INT32 accumulator buffer] <-- (+=) <-- [south de-skew] <---+
//                    |
//                    +--> N x post_proc (ReLU + shift + sat) --> [INT8 out buffer] --> host
//
// Scratchpad layout (one entry = one N-wide row vector):
//   weight scratchpad : a tile is N consecutive entries, entry r = B[r][0..N-1]
//   act scratchpad    : entry m = A[m][0..N-1]
//   acc/out buffers   : entry m = C[m][0..N-1]   (INT32 / INT8)
//
// The accumulator buffer lets software tile a large K dimension: issue the
// first K-tile with accumulate=0 and the rest with accumulate=1; the INT8 out
// buffer always holds post_proc(current accumulator).
// -----------------------------------------------------------------------------
module tpu_top #(
    parameter int N       = 8,
    parameter int DATA_W  = 8,
    parameter int ACC_W   = 32,
    parameter int W_DEPTH = 1024,
    parameter int A_DEPTH = 1024,
    parameter int O_DEPTH = 1024,
    parameter int W_AW    = $clog2(W_DEPTH),
    parameter int A_AW    = $clog2(A_DEPTH),
    parameter int O_AW    = $clog2(O_DEPTH),
    parameter int ROWS_W  = A_AW + 1
) (
    input  logic                clk,
    input  logic                rst_n,

    // host write port: weight scratchpad
    input  logic                wmem_we,
    input  logic [W_AW-1:0]     wmem_waddr,
    input  logic [N*DATA_W-1:0] wmem_wdata,
    // host write port: activation scratchpad
    input  logic                amem_we,
    input  logic [A_AW-1:0]     amem_waddr,
    input  logic [N*DATA_W-1:0] amem_wdata,
    // host read port: results
    input  logic [O_AW-1:0]     out_raddr,
    output logic [N*DATA_W-1:0] out_rdata,     // INT8 post-processed
    output logic [N*ACC_W-1:0]  acc_rdata,     // raw INT32 accumulators

    // command interface
    input  logic                cmd_valid,
    output logic                cmd_ready,
    input  logic [W_AW-1:0]     cmd_w_addr,
    input  logic [A_AW-1:0]     cmd_a_addr,
    input  logic [O_AW-1:0]     cmd_o_addr,
    input  logic [ROWS_W-1:0]   cmd_rows,
    input  logic                cmd_accumulate,
    input  logic [4:0]          cmd_shift,
    input  logic                cmd_relu,

    output logic                busy,
    output logic [31:0]         perf_busy_cycles,   // cycles with work in flight
    output logic [31:0]         perf_rows_streamed  // activation rows pushed into the array
);

    // pipeline depth from activation-read issue to aligned south-edge output:
    // 1 (SRAM) + (N-1) (west skew) + N (array) + (N-1) (south de-skew) + 1 = 2N
    localparam int LAT = 2 * N;

    // ---------------- scratchpads ----------------
    logic [N*DATA_W-1:0] wmem   [W_DEPTH];
    logic [N*DATA_W-1:0] amem   [A_DEPTH];
    logic [N*ACC_W-1:0]  accmem [O_DEPTH];
    logic [N*DATA_W-1:0] outmem [O_DEPTH];

    logic                wmem_re, amem_re;
    logic [W_AW-1:0]     wmem_raddr;
    logic [A_AW-1:0]     amem_raddr;
    logic [N*DATA_W-1:0] wmem_rdata, amem_rdata;

    always_ff @(posedge clk) begin
        if (wmem_we) wmem[wmem_waddr] <= wmem_wdata;
        if (amem_we) amem[amem_waddr] <= amem_wdata;
        if (wmem_re) wmem_rdata <= wmem[wmem_raddr];
        if (amem_re) amem_rdata <= amem[amem_raddr];
    end

    assign out_rdata = outmem[out_raddr];
    assign acc_rdata = accmem[out_raddr];

    // ---------------- controller ----------------
    logic            load_weight, load_bank, act_valid, act_bank;
    logic            meta_valid, meta_acc, meta_relu;
    logic [O_AW-1:0] meta_o_addr;
    logic [4:0]      meta_shift;
    logic            pipe_empty;
    logic [1:0]      ctrl_state;

    tpu_controller #(
        .N(N), .W_AW(W_AW), .A_AW(A_AW), .O_AW(O_AW), .ROWS_W(ROWS_W)
    ) u_ctrl (
        .clk, .rst_n,
        .cmd_valid, .cmd_ready, .cmd_w_addr, .cmd_a_addr, .cmd_o_addr,
        .cmd_rows, .cmd_accumulate, .cmd_shift, .cmd_relu,
        .pipe_empty,
        .wmem_re, .wmem_raddr, .amem_re, .amem_raddr,
        .load_weight, .load_bank, .act_valid, .act_bank,
        .meta_valid, .meta_o_addr, .meta_accumulate(meta_acc),
        .meta_shift, .meta_relu,
        .state_o(ctrl_state)
    );

    // ---------------- west edge: gate + skew (data and bank tag together) ----------------
    localparam int LANE_W = DATA_W + 1;
    logic [N*LANE_W-1:0] skew_in, skew_out;
    logic [N*DATA_W-1:0] arr_act;
    logic [N-1:0]        arr_bank;

    genvar i;
    generate
        for (i = 0; i < N; i++) begin : g_west
            // idle cycles inject zeros so they contribute nothing to any sum
            assign skew_in[i*LANE_W +: LANE_W] =
                act_valid ? {act_bank, amem_rdata[i*DATA_W +: DATA_W]} : '0;
            assign arr_act[i*DATA_W +: DATA_W] = skew_out[i*LANE_W +: DATA_W];
            assign arr_bank[i]                 = skew_out[i*LANE_W + DATA_W];
        end
    endgenerate

    skew_buffer #(.LANES(N), .WIDTH(LANE_W), .REVERSE(1'b0)) u_skew_in (
        .clk, .rst_n, .din(skew_in), .dout(skew_out)
    );

    // ---------------- the array ----------------
    logic [N*ACC_W-1:0] arr_psum, deskew_psum;

    systolic_array #(.N(N), .DATA_W(DATA_W), .ACC_W(ACC_W)) u_array (
        .clk, .rst_n,
        .load_weight, .load_bank,
        .w_in        (wmem_rdata),
        .act_in      (arr_act),
        .act_bank_in (arr_bank),
        .psum_out    (arr_psum)
    );

    // ---------------- south edge: de-skew ----------------
    skew_buffer #(.LANES(N), .WIDTH(ACC_W), .REVERSE(1'b1)) u_skew_out (
        .clk, .rst_n, .din(arr_psum), .dout(deskew_psum)
    );

    // ---------------- metadata delay line (matches LAT) ----------------
    logic            m_valid [LAT];
    logic [O_AW-1:0] m_addr  [LAT];
    logic            m_acc   [LAT];
    logic            m_relu  [LAT];
    logic [4:0]      m_shift [LAT];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int s = 0; s < LAT; s++) begin
                m_valid[s] <= 1'b0;
                m_addr[s]  <= '0;
                m_acc[s]   <= 1'b0;
                m_relu[s]  <= 1'b0;
                m_shift[s] <= '0;
            end
        end else begin
            m_valid[0] <= meta_valid;
            m_addr[0]  <= meta_o_addr;
            m_acc[0]   <= meta_acc;
            m_relu[0]  <= meta_relu;
            m_shift[0] <= meta_shift;
            for (int s = 1; s < LAT; s++) begin
                m_valid[s] <= m_valid[s-1];
                m_addr[s]  <= m_addr[s-1];
                m_acc[s]   <= m_acc[s-1];
                m_relu[s]  <= m_relu[s-1];
                m_shift[s] <= m_shift[s-1];
            end
        end
    end

    always_comb begin
        pipe_empty = !meta_valid;
        for (int s = 0; s < LAT; s++) pipe_empty = pipe_empty && !m_valid[s];
    end

    // ---------------- accumulate + post-process + write-back ----------------
    wire             wb_valid = m_valid[LAT-1];
    wire [O_AW-1:0]  wb_addr  = m_addr[LAT-1];
    wire             wb_acc   = m_acc[LAT-1];
    wire             wb_relu  = m_relu[LAT-1];
    wire [4:0]       wb_shift = m_shift[LAT-1];

    logic [N*ACC_W-1:0]  acc_old, acc_new;
    logic [N*DATA_W-1:0] q_out;

    assign acc_old = accmem[wb_addr];

    generate
        for (i = 0; i < N; i++) begin : g_post
            assign acc_new[i*ACC_W +: ACC_W] =
                (wb_acc ? acc_old[i*ACC_W +: ACC_W] : '0) + deskew_psum[i*ACC_W +: ACC_W];

            post_proc #(.ACC_W(ACC_W), .DATA_W(DATA_W)) u_pp (
                .psum_in   (acc_new[i*ACC_W +: ACC_W]),
                .shift_amt (wb_shift),
                .relu_en   (wb_relu),
                .act_out   (q_out[i*DATA_W +: DATA_W])
            );
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (wb_valid) begin
            accmem[wb_addr] <= acc_new;
            outmem[wb_addr] <= q_out;
        end
    end

    // ---------------- status / performance counters ----------------
    assign busy = !cmd_ready || (ctrl_state != 2'd0) || !pipe_empty;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_busy_cycles   <= '0;
            perf_rows_streamed <= '0;
        end else begin
            if (busy)       perf_busy_cycles   <= perf_busy_cycles + 1;
            if (meta_valid) perf_rows_streamed <= perf_rows_streamed + 1;
        end
    end

endmodule
