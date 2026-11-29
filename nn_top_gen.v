// Parametrizable full network: layer 1 computes P neurons at a time.
module nn_top_gen #(
    parameter P       = 4,      // parallel lanes: 1, 2, 4, 8 or 16
    parameter ACC_W   = 24,     // accumulator width (22 or more keeps results exact)
    parameter SHIFT   = 11,
    parameter W1_FILE = "C:/Users/RAGUPATHY/vlsi_ai/hex/w1_p4.hex",
    parameter B1_FILE = "C:/Users/RAGUPATHY/vlsi_ai/hex/b1_p4.hex",
    parameter W2_FILE = "C:/Users/RAGUPATHY/vlsi_ai/hex/w2.hex",
    parameter B2_FILE = "C:/Users/RAGUPATHY/vlsi_ai/hex/b2.hex",
    parameter GROUPS  = 32 / P,            // do not override
    parameter G_AW    = $clog2(GROUPS)     // do not override
)(
    input  wire              clk,
    input  wire              rst,
    input  wire              start,
    output wire [9:0]        in_addr,
    input  wire signed [7:0] in_data,
    output wire [3:0]        digit,
    output wire              done
);
    wire                    l1_valid, l1_done, l2_valid;
    wire [G_AW-1:0]         l1_grp;
    wire [8*P-1:0]          l1_act;
    wire [4:0]              hid_addr;
    wire [3:0]              l2_idx;
    wire signed [ACC_W-1:0] l2_acc;

    reg        [7:0] hid_mem [0:31];
    reg signed [7:0] hid_data;
    integer k;

    always @(posedge clk) begin
        if (l1_valid)
            for (k = 0; k < P; k = k + 1)
                hid_mem[l1_grp*P + k] <= l1_act[8*k +: 8];
        hid_data <= hid_mem[hid_addr];
    end

    layer_par #(.N_IN(784), .N_OUT(32), .P(P), .ACC_W(ACC_W), .SHIFT(SHIFT),
                .W_FILE(W1_FILE), .B_FILE(B1_FILE))
        u_l1 (.clk(clk), .rst(rst), .start(start),
              .in_addr(in_addr), .in_data(in_data),
              .out_valid(l1_valid), .out_grp(l1_grp),
              .out_act(l1_act), .done(l1_done));

    layer #(.N_IN(32), .N_OUT(10), .ACC_W(ACC_W), .SHIFT(SHIFT),
            .W_FILE(W2_FILE), .B_FILE(B2_FILE))
        u_l2 (.clk(clk), .rst(rst), .start(l1_done),
              .in_addr(hid_addr), .in_data(hid_data),
              .out_valid(l2_valid), .out_idx(l2_idx),
              .out_acc(l2_acc), .out_act(), .done(done));

    argmax #(.ACC_W(ACC_W), .IDX_W(4))
        u_max (.clk(clk), .rst(rst), .in_valid(l2_valid),
               .in_idx(l2_idx), .in_score(l2_acc), .best_idx(digit));
endmodule