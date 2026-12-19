// Parameterized signed multiply-accumulate unit.
// W   : operand width (weight and activation), signed
// ACC : accumulator width, set by the protocol rule ACC = 2*W + 6
module mac #(
    parameter W   = 8,
    parameter ACC = 2*W + 6
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  en,
    input  wire signed [W-1:0]   a,
    input  wire signed [W-1:0]   b,
    output reg  signed [ACC-1:0] acc
);
    wire signed [2*W-1:0] prod = a * b;

    always @(posedge clk) begin
        if (rst)
            acc <= {ACC{1'b0}};
        else if (en)
            acc <= acc + prod;
    end
endmodule
