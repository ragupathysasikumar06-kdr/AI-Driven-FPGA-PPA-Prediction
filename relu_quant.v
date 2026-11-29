module relu_quant #(parameter ACC_W = 24, parameter SHIFT = 11)(
    input  wire signed [ACC_W-1:0] acc_in,
    output wire        [7:0]       out
);
    wire signed [ACC_W-1:0] shifted = acc_in >>> SHIFT;

    assign out = acc_in[ACC_W-1] ? 8'd0 :          // negative -> ReLU gives 0
                 (shifted > 127)  ? 8'd127 :       // too big -> clip
                                    shifted[7:0];
endmodule