  localparam [1:0] FETCH = 2'd0, EXEC = 2'd1;

  reg [1:0]  state = FETCH;
  reg [31:0] pc = 0;
  reg [15:0] ir = 0;
  reg [31:0] r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  reg [31:0] acc = 0;
  reg [31:0] sum = 0;
  reg [31:0] cycles = 0;

  // Program: r0 = 0 (sum), r2 = 1 (i), r3 = 10 (N);
  //          loop: r0 += r2; r2 += 1; while (r2 != r3)
  function automatic [15:0] instr(input [31:0] addr);
    begin
      if (addr == 32'd0)       instr = 16'h0100;  // LDI  r0, 0
      else if (addr == 32'd1)  instr = 16'h1201;  // LDI  r2, 1
      else if (addr == 32'd2)  instr = 16'h130A;  // LDI  r3, 10
      else if (addr == 32'd3)  instr = 16'h4000;  // ADD  r0, r2
      else if (addr == 32'd4)  instr = 16'h8201;  // ADDI r2, 1
      else if (addr == 32'd5)  instr = 16'h9304;  // BNE  r3, +4
      else if (addr == 32'd6)  instr = 16'hF000;  // HALT
      else                     instr = 16'hF000;  // HALT
    end
  endfunction

  function automatic [31:0] regv(input [1:0] idx);
    begin
      if (idx == 2'd0) regv = r0;
      else if (idx == 2'd1) regv = r1;
      else if (idx == 2'd2) regv = r2;
      else regv = r3;
    end
  endfunction

  wire [3:0]  op  = ir[15:12];
  wire [1:0]  rd  = ir[11:10];
  wire [1:0]  rs  = ir[9:8];
  wire [31:0] imm = {24'd0, ir[7:0]};
  wire [31:0] rhs = regv(rs);
  wire [31:0] alu_add = acc + rhs;
  wire [31:0] alu_sub = acc - rhs;
  wire [31:0] alu_and = acc & rhs;
  wire [31:0] alu_slt = (acc < rhs) ? 32'd1 : 32'd0;
  wire [31:0] alu_shl = acc << imm[4:0];
  wire        is_halt = (op == 4'hF);
  wire        br_taken = (op == 4'h9) && (acc != rhs);

  always @(posedge clk) begin
    cycles <= cycles + 32'd1;
    if (state == FETCH) begin
      ir    <= instr(pc);
      acc   <= regv(rd);
      state <= EXEC;
    end else begin
      if (!is_halt) begin
        if (op == 4'h0) begin          // LDI rd, imm
          if (rd == 2'd0) r0 <= imm;
          else if (rd == 2'd1) r1 <= imm;
          else if (rd == 2'd2) r2 <= imm;
          else r3 <= imm;
        end else if (op == 4'h4) begin // ADD rd, rs
          if (rd == 2'd0) r0 <= alu_add;
          else if (rd == 2'd1) r1 <= alu_add;
          else if (rd == 2'd2) r2 <= alu_add;
          else r3 <= alu_add;
        end else if (op == 4'h5) begin // SUB rd, rs
          if (rd == 2'd0) r0 <= alu_sub;
          else if (rd == 2'd1) r1 <= alu_sub;
          else if (rd == 2'd2) r2 <= alu_sub;
          else r3 <= alu_sub;
        end else if (op == 4'h3) begin // AND rd, rs
          if (rd == 2'd0) r0 <= alu_and;
          else if (rd == 2'd1) r1 <= alu_and;
          else if (rd == 2'd2) r2 <= alu_and;
          else r3 <= alu_and;
        end else if (op == 4'h6) begin // SLT rd, rs
          if (rd == 2'd0) r0 <= alu_slt;
          else if (rd == 2'd1) r1 <= alu_slt;
          else if (rd == 2'd2) r2 <= alu_slt;
          else r3 <= alu_slt;
        end else if (op == 4'h7) begin // SHL rd, imm
          if (rd == 2'd0) r0 <= alu_shl;
          else if (rd == 2'd1) r1 <= alu_shl;
          else if (rd == 2'd2) r2 <= alu_shl;
          else r3 <= alu_shl;
        end else if (op == 4'h8) begin // ADDI rd, imm
          if (rd == 2'd0) r0 <= acc + imm;
          else if (rd == 2'd1) r1 <= acc + imm;
          else if (rd == 2'd2) r2 <= acc + imm;
          else r3 <= acc + imm;
        end
      end
      if (br_taken) pc <= pc + 32'd4;
      else if (op == 4'h9) pc <= pc + 32'd4;
      else pc <= pc + 32'd4;
      sum   <= r0 + r2;
      state <= FETCH;
    end
  end
