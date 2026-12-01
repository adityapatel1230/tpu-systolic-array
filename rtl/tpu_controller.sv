// -----------------------------------------------------------------------------
// tpu_controller.sv - Command sequencer with double-buffered weight loading
//
// Main FSM (what the datapath is doing):
//
//   IDLE -> LOAD_WEIGHTS -> STREAM_COMPUTE -> DRAIN_OUTPUT -> IDLE
//                ^               |  ^              |
//                |               +--+ next tile    |
//                |              already loaded:    |
//                |              zero-bubble hop    |
//                +---------------------------------+ new command arrived
//
// One command = "multiply M activation rows (activation scratchpad) by one
// N x N weight tile (weight scratchpad) and write / accumulate the M result
// rows into the accumulator buffer".
//
// Two cooperating sequencers:
//   * Weight loader : pops the command queue and shifts the tile's N rows
//                     (row N-1 first) into the *inactive* weight bank. It runs
//                     while the streamer is still pushing the previous tile, so
//                     the N-cycle weight load is hidden behind compute.
//   * Streamer      : the main FSM. Streams M activation rows tagged with the
//                     bank their weights live in. If the next tile is already
//                     loaded when the last row issues, it starts the next tile
//                     on the very next cycle.
//
// Safety: a per-bank counter marks a bank "in use" for 2N-3 cycles after the
// last activation tagged with it was issued (derived below: the exact time
// that activation needs to reach the last PE). The loader never writes a bank
// that is still in use.
// -----------------------------------------------------------------------------
module tpu_controller #(
    parameter int N      = 8,
    parameter int W_AW   = 8,
    parameter int A_AW   = 8,
    parameter int O_AW   = 8,
    parameter int ROWS_W = 9
) (
    input  logic              clk,
    input  logic              rst_n,

    // command interface (valid/ready)
    input  logic              cmd_valid,
    output logic              cmd_ready,
    input  logic [W_AW-1:0]   cmd_w_addr,
    input  logic [A_AW-1:0]   cmd_a_addr,
    input  logic [O_AW-1:0]   cmd_o_addr,
    input  logic [ROWS_W-1:0] cmd_rows,
    input  logic              cmd_accumulate,
    input  logic [4:0]        cmd_shift,
    input  logic              cmd_relu,

    // from the datapath: no result rows left in flight
    input  logic              pipe_empty,

    // weight scratchpad read port (1-cycle synchronous read)
    output logic              wmem_re,
    output logic [W_AW-1:0]   wmem_raddr,
    // activation scratchpad read port (1-cycle synchronous read)
    output logic              amem_re,
    output logic [A_AW-1:0]   amem_raddr,

    // array control, aligned with the scratchpad read data (1 cycle later)
    output logic              load_weight,
    output logic              load_bank,
    output logic              act_valid,
    output logic              act_bank,

    // per-row metadata, aligned with the activation read *issue* cycle
    output logic              meta_valid,
    output logic [O_AW-1:0]   meta_o_addr,
    output logic              meta_accumulate,
    output logic [4:0]        meta_shift,
    output logic              meta_relu,

    output logic [1:0]        state_o
);

    typedef enum logic [1:0] {
        IDLE           = 2'd0,
        LOAD_WEIGHTS   = 2'd1,
        STREAM_COMPUTE = 2'd2,
        DRAIN_OUTPUT   = 2'd3
    } state_t;

    typedef enum logic [1:0] {
        L_IDLE  = 2'd0,
        L_LOAD  = 2'd1,
        L_READY = 2'd2
    } lstate_t;

    // Minimum safe "bank in use" window. An activation issued at cycle t0 is
    // last consumed by PE(N-1,N-1) during cycle t0 + 2N - 1 (1 SRAM + (N-1)
    // skew + (N-1) east hops). A weight read issued at cycle s shifts *every*
    // row of the bank at the end of cycle s+1, so we need s >= t0 + 2N - 2.
    // The counter is loaded at the end of t0 and reaches 0 at t0 + 1 + BUSY,
    // giving BUSY >= 2N - 3. Verified in simulation: 2N-3 passes, 2N-4 fails.
    localparam int BUSY_CYCLES = 2 * N - 3;
    localparam int BUSY_W      = $clog2(BUSY_CYCLES + 1);
    localparam int LCNT_W      = $clog2(N + 1);

    // ---------------- 1-entry command queue ----------------
    logic              q_valid;
    logic [W_AW-1:0]   q_w_addr;
    logic [A_AW-1:0]   q_a_addr;
    logic [O_AW-1:0]   q_o_addr;
    logic [ROWS_W-1:0] q_rows;
    logic              q_acc, q_relu;
    logic [4:0]        q_shift;

    // ---------------- loader slot ----------------
    lstate_t           lstate;
    logic [W_AW-1:0]   l_w_addr;
    logic [A_AW-1:0]   l_a_addr;
    logic [O_AW-1:0]   l_o_addr;
    logic [ROWS_W-1:0] l_rows;
    logic              l_acc, l_relu, l_bank;
    logic [4:0]        l_shift;
    logic [LCNT_W-1:0] lcnt;
    logic              next_bank;

    // ---------------- streamer slot ----------------
    state_t            state;
    logic [A_AW-1:0]   c_a_addr;
    logic [O_AW-1:0]   c_o_addr;
    logic [ROWS_W-1:0] c_rows;
    logic              c_acc, c_relu, c_bank;
    logic [4:0]        c_shift;
    logic [ROWS_W-1:0] scnt;

    logic [BUSY_W-1:0] bank_busy [2];

    logic l_pop, issue_w, issue_a, last_row, s_take, work_pending;

    assign cmd_ready = !q_valid;
    assign state_o   = state;

    // loader pops the queue whenever its slot is free
    assign l_pop   = q_valid && (lstate == L_IDLE);
    // loader issues one weight-row read per cycle once its target bank is free
    assign issue_w = (lstate == L_LOAD) && (bank_busy[l_bank] == '0);

    assign issue_a  = (state == STREAM_COMPUTE);
    assign last_row = issue_a && (scnt == c_rows - 1'b1);

    // streamer takes a fully loaded tile
    always_comb begin
        s_take = 1'b0;
        if (lstate == L_READY) begin
            case (state)
                IDLE, LOAD_WEIGHTS, DRAIN_OUTPUT: s_take = 1'b1;
                STREAM_COMPUTE:                   s_take = last_row;
                default:                          s_take = 1'b0;
            endcase
        end
    end

    assign work_pending = q_valid || (lstate != L_IDLE);

    // scratchpad addresses
    assign wmem_re    = issue_w;
    assign wmem_raddr = l_w_addr + W_AW'(N - 1) - W_AW'(lcnt);
    assign amem_re    = issue_a;
    assign amem_raddr = c_a_addr + A_AW'(scnt);

    // metadata at issue time (top level delays it to the array's south edge)
    assign meta_valid      = issue_a;
    assign meta_o_addr     = c_o_addr + O_AW'(scnt);
    assign meta_accumulate = c_acc;
    assign meta_shift      = c_shift;
    assign meta_relu       = c_relu;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_valid      <= 1'b0;
            q_w_addr     <= '0; q_a_addr <= '0; q_o_addr <= '0; q_rows <= '0;
            q_acc        <= 1'b0; q_relu <= 1'b0; q_shift <= '0;
            lstate       <= L_IDLE;
            l_w_addr     <= '0; l_a_addr <= '0; l_o_addr <= '0; l_rows <= '0;
            l_acc        <= 1'b0; l_relu <= 1'b0; l_shift <= '0; l_bank <= 1'b0;
            lcnt         <= '0;
            next_bank    <= 1'b0;
            state        <= IDLE;
            c_a_addr     <= '0; c_o_addr <= '0; c_rows <= '0;
            c_acc        <= 1'b0; c_relu <= 1'b0; c_shift <= '0; c_bank <= 1'b0;
            scnt         <= '0;
            bank_busy[0] <= '0;
            bank_busy[1] <= '0;
            load_weight  <= 1'b0;
            load_bank    <= 1'b0;
            act_valid    <= 1'b0;
            act_bank     <= 1'b0;
        end else begin
            // ---------------- command queue ----------------
            if (cmd_valid && cmd_ready) begin
                q_valid  <= 1'b1;
                q_w_addr <= cmd_w_addr; q_a_addr <= cmd_a_addr; q_o_addr <= cmd_o_addr;
                q_rows   <= cmd_rows;   q_acc    <= cmd_accumulate;
                q_shift  <= cmd_shift;  q_relu   <= cmd_relu;
            end else if (l_pop) begin
                q_valid  <= 1'b0;
            end

            // ---------------- array control (1-cycle SRAM latency) ----------------
            load_weight <= issue_w;
            load_bank   <= l_bank;
            act_valid   <= issue_a;
            act_bank    <= c_bank;

            // ---------------- bank-in-use tracking ----------------
            for (int b = 0; b < 2; b++) begin
                if (issue_a && (c_bank == (b == 1)))
                    bank_busy[b] <= BUSY_W'(BUSY_CYCLES);
                else if (bank_busy[b] != '0)
                    bank_busy[b] <= bank_busy[b] - 1'b1;
            end

            // ---------------- weight loader ----------------
            case (lstate)
                L_IDLE: begin
                    if (l_pop) begin
                        l_w_addr  <= q_w_addr; l_a_addr <= q_a_addr; l_o_addr <= q_o_addr;
                        l_rows    <= q_rows;   l_acc    <= q_acc;
                        l_shift   <= q_shift;  l_relu   <= q_relu;
                        l_bank    <= next_bank;
                        next_bank <= ~next_bank;
                        lcnt      <= '0;
                        lstate    <= L_LOAD;
                    end
                end
                L_LOAD: begin
                    if (issue_w) begin
                        if (lcnt == LCNT_W'(N - 1)) begin
                            lcnt   <= '0;
                            lstate <= L_READY;
                        end else begin
                            lcnt <= lcnt + 1'b1;
                        end
                    end
                end
                L_READY: begin
                    if (s_take) lstate <= L_IDLE;
                end
                default: lstate <= L_IDLE;
            endcase

            // ---------------- streamer (main FSM) ----------------
            if (s_take) begin
                c_a_addr <= l_a_addr; c_o_addr <= l_o_addr; c_rows <= l_rows;
                c_acc    <= l_acc;    c_shift  <= l_shift;  c_relu <= l_relu;
                c_bank   <= l_bank;
                scnt     <= '0;
                state    <= (l_rows == '0) ? DRAIN_OUTPUT : STREAM_COMPUTE;
            end else begin
                case (state)
                    IDLE: begin
                        if (work_pending) state <= LOAD_WEIGHTS;
                    end
                    LOAD_WEIGHTS: ;  // waiting for the loader to finish the tile
                    STREAM_COMPUTE: begin
                        if (last_row) begin
                            scnt  <= '0;
                            state <= work_pending ? LOAD_WEIGHTS : DRAIN_OUTPUT;
                        end else begin
                            scnt <= scnt + 1'b1;
                        end
                    end
                    DRAIN_OUTPUT: begin
                        if (work_pending)    state <= LOAD_WEIGHTS;
                        else if (pipe_empty) state <= IDLE;
                    end
                endcase
            end
        end
    end

endmodule
