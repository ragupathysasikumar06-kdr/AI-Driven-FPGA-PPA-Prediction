`timescale 1ns/1ps
module tb_nn_gen;
    // ---- configuration under test: edit these lines to try another one ----
    localparam P_T     = 8;
    localparam ACC_T   = 22;
    localparam W1_NAME = "w1_p8.hex";     // must match P_T
    localparam B1_NAME = "b1_p8.hex";     // must match P_T
    // -----------------------------------------------------------------------
    localparam HEXDIR  = "C:/Users/RAGUPATHY/vlsi_ai/hex/";
    localparam NUM_IMG = 100;

    reg clk = 0, rst = 1, start = 0;
    wire [9:0] in_addr;
    reg  signed [7:0] in_data;
    wire [3:0] digit;
    wire       done;

    reg signed [7:0] all_img   [0:100*784-1];
    reg [31:0]       exp_score [0:100*10-1];
    reg [3:0]        exp_pred  [0:99];

    integer img = 0, img_base = 0;
    integer cycles = 0, last_cycles = 0, counting = 0;
    integer score_checks = 0, score_errors = 0, pred_errors = 0;

    nn_top_gen #(.P(P_T), .ACC_W(ACC_T), .SHIFT(11),
                 .W1_FILE({HEXDIR, W1_NAME}), .B1_FILE({HEXDIR, B1_NAME}),
                 .W2_FILE({HEXDIR, "w2.hex"}), .B2_FILE({HEXDIR, "b2.hex"}))
        dut (.clk(clk), .rst(rst), .start(start),
             .in_addr(in_addr), .in_data(in_data), .digit(digit), .done(done));

    always #5 clk = ~clk;

    always @(posedge clk) in_data <= all_img[img_base + in_addr];
    always @(posedge clk) if (counting) cycles = cycles + 1;

    always @(posedge clk) begin
        if (dut.l2_valid) begin
            score_checks = score_checks + 1;
            if ({{(32-ACC_T){dut.l2_acc[ACC_T-1]}}, dut.l2_acc} !== exp_score[img*10 + dut.l2_idx]) begin
                score_errors = score_errors + 1;
                $display("FAIL score: img %0d class %0d", img, dut.l2_idx);
            end
        end
    end

    initial begin
        $readmemh({HEXDIR, "test_images.hex"},     all_img);
        $readmemh({HEXDIR, "expected_logits.hex"}, exp_score);
        $readmemh({HEXDIR, "expected_pred.hex"},   exp_pred);
        repeat (4) @(posedge clk);
        #1 rst = 0;
        for (img = 0; img < NUM_IMG; img = img + 1) begin
            img_base = img * 784;
            @(posedge clk); #1 start = 1; cycles = 0; counting = 1;
            @(posedge clk); #1 start = 0;
            wait (done);
            last_cycles = cycles;
            if (digit !== exp_pred[img]) begin
                pred_errors = pred_errors + 1;
                $display("FAIL digit: img %0d got %0d expected %0d", img, digit, exp_pred[img]);
            end
            @(posedge clk); #1 counting = 0;
        end
        $display("config P=%0d ACC_W=%0d: %0d cycles per image", P_T, ACC_T, last_cycles);
        $display("checked %0d scores, %0d errors", score_checks, score_errors);
        $display("checked %0d predictions, %0d errors", NUM_IMG, pred_errors);
        if (score_errors == 0 && pred_errors == 0) $display("ALL GENERIC NETWORK TESTS PASSED");
        else                                       $display("GENERIC NETWORK TESTS FAILED");
        $finish;
    end
endmodule