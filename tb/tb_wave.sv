// -----------------------------------------------------------------------------
// tb_wave.sv - Self-checking SystemVerilog testbench used for waveform capture
//
// Runs two back-to-back 4x4 tiles (different weights, so both weight banks are
// used) through tpu_top and dumps a VCD. Open it with:  make wave
// No cocotb needed - plain Icarus Verilog.
// -----------------------------------------------------------------------------
`timescale 1ns/1ps
module tb_wave;
    localparam int N = 4, M = 6;

    logic clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    logic              wmem_we = 0, amem_we = 0, cmd_valid = 0;
    logic [7:0]        wmem_waddr = 0, amem_waddr = 0, out_raddr = 0;
    logic [N*8-1:0]    wmem_wdata = 0, amem_wdata = 0, out_rdata;
    logic [N*32-1:0]   acc_rdata;
    logic              cmd_ready, busy;
    logic [7:0]        cmd_w_addr = 0, cmd_a_addr = 0, cmd_o_addr = 0;
    logic [8:0]        cmd_rows = 0;
    logic [31:0]       perf_busy_cycles, perf_rows_streamed;

    tpu_top #(.N(N), .W_DEPTH(256), .A_DEPTH(256), .O_DEPTH(256)) dut (
        .clk, .rst_n,
        .wmem_we, .wmem_waddr, .wmem_wdata,
        .amem_we, .amem_waddr, .amem_wdata,
        .out_raddr, .out_rdata, .acc_rdata,
        .cmd_valid, .cmd_ready, .cmd_w_addr, .cmd_a_addr, .cmd_o_addr, .cmd_rows,
        .cmd_accumulate(1'b0), .cmd_shift(5'd0), .cmd_relu(1'b0),
        .busy, .perf_busy_cycles, .perf_rows_streamed
    );

    int A [M][N];
    int B0 [N][N], B1 [N][N];
    int errors = 0;

    logic [N*8-1:0] v0, v1;

    task automatic issue(input int w, input int a, input int o);
        @(negedge clk);
        cmd_valid = 1; cmd_w_addr = w; cmd_a_addr = a; cmd_o_addr = o; cmd_rows = M;
        @(posedge clk);
        while (!cmd_ready) @(posedge clk);
        @(negedge clk);
        cmd_valid = 0;
    endtask

    initial begin
        $dumpfile("sim_build/wave/tpu_wave.vcd");
        $dumpvars(0, tb_wave);

        // A[m][k] = 10*m + k + 1 ; B0 = identity * 2 ; B1[k][n] = (k == n) ? -1 : (k + n)
        for (int m = 0; m < M; m++) for (int k = 0; k < N; k++) A[m][k] = 10 * m + k + 1;
        for (int k = 0; k < N; k++) for (int n = 0; n < N; n++) begin
            B0[k][n] = (k == n) ? 2 : 0;
            B1[k][n] = (k == n) ? -1 : (k + n);
        end

        repeat (3) @(posedge clk);
        rst_n = 1;

        // scratchpads: tile 0 weights @0, tile 1 weights @N, activations @0
        for (int r = 0; r < N; r++) begin
            for (int i = 0; i < N; i++) begin
                v0[i*8 +: 8] = B0[r][i];
                v1[i*8 +: 8] = B1[r][i];
            end
            @(negedge clk); wmem_we = 1; wmem_waddr = r;     wmem_wdata = v0;
            @(negedge clk); wmem_we = 1; wmem_waddr = N + r; wmem_wdata = v1;
        end
        for (int m = 0; m < M; m++) begin
            for (int i = 0; i < N; i++) v0[i*8 +: 8] = A[m][i];
            @(negedge clk); wmem_we = 0; amem_we = 1; amem_waddr = m; amem_wdata = v0;
        end
        @(negedge clk); amem_we = 0;

        issue(0, 0, 0);       // C0 = A @ B0  -> out rows 0..M-1
        issue(N, 0, 16);      // C1 = A @ B1  -> out rows 16..16+M-1 (other weight bank)
        @(posedge clk); while (busy) @(posedge clk);

        for (int m = 0; m < M; m++) begin
            for (int t = 0; t < 2; t++) begin
                out_raddr = (t == 0) ? m : 16 + m;
                #1;
                for (int n = 0; n < N; n++) begin
                    int exp, got;
                    exp = 0;
                    for (int k = 0; k < N; k++) exp += A[m][k] * ((t == 0) ? B0[k][n] : B1[k][n]);
                    got = $signed(acc_rdata[n*32 +: 32]);
                    if (got !== exp) begin
                        $display("MISMATCH tile %0d C[%0d][%0d] got %0d exp %0d", t, m, n, got, exp);
                        errors++;
                    end
                end
            end
        end
        $display("tb_wave: %0d rows streamed in %0d busy cycles, %0d errors",
                 perf_rows_streamed, perf_busy_cycles, errors);
        if (errors == 0) $display("TB_WAVE PASS"); else $display("TB_WAVE FAIL");
        $finish;
    end
endmodule
