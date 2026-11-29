"""Run the Vivado flow for many configurations of the accelerator and collect PPA results."""
import csv, itertools, os, re, subprocess, sys, time

VIVADO = r"C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat"
PART   = "xc7k70tfbv676-1"

LANES  = [1, 2, 4, 8, 16]
ACC_W  = [22, 24, 32]
CLK_NS = [6.0, 8.0, 10.0]
TEST_CONFIGS = [(4, 24, 10.0), (8, 22, 8.0)]       # used with --test

ROOT = os.path.dirname(os.path.abspath(__file__))
def fwd(p): return p.replace("\\", "/")
RTL     = fwd(os.path.join(ROOT, "rtl"))
HEX     = fwd(os.path.join(ROOT, "hex"))
RUNS    = os.path.join(ROOT, "ppa", "runs")
RESULTS = os.path.join(ROOT, "ppa", "results.csv")
RTL_FILES = ["mac_unit.v", "relu_quant.v", "weight_rom.v", "layer.v",
             "layer_par.v", "argmax.v", "nn_top_gen.v"]

FIELDS = ["name", "P", "ACC_W", "CLK_NS", "LUT", "FF", "BRAM", "DSP",
          "WNS_NS", "POWER_W", "FMAX_MHZ", "CYCLES", "RUN_S", "STATUS"]

WRAPPER = """module ppa_top (
    input  wire clk, input wire rst, input wire start,
    output wire [9:0] in_addr, input wire signed [7:0] in_data,
    output wire [3:0] digit, output wire done);
    nn_top_gen #(.P({p}), .ACC_W({acc}), .SHIFT(11),
        .W1_FILE("{hex}/w1_p{p}.hex"), .B1_FILE("{hex}/b1_p{p}.hex"),
        .W2_FILE("{hex}/w2.hex"), .B2_FILE("{hex}/b2.hex"))
      u (.clk(clk), .rst(rst), .start(start), .in_addr(in_addr),
         .in_data(in_data), .digit(digit), .done(done));
endmodule
"""

TCL = r"""
set out "@OUT@"
read_verilog "@OUT@/ppa_top.v"
foreach f {@FILES@} { read_verilog "@RTL@/$f" }
set fh [open "$out/clk.xdc" w]
puts $fh "create_clock -period @CLK@ -name clk \[get_ports clk\]"
close $fh
read_xdc "$out/clk.xdc"
synth_design -top ppa_top -part @PART@
opt_design
place_design
route_design
report_utilization -file "$out/util.rpt"
report_power -file "$out/power.rpt"
report_timing_summary -file "$out/timing.rpt"
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set fh [open "$out/wns.txt" w]
puts $fh $wns
close $fh
"""

def grab(text, pattern):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None

def run_one(p, acc, clk):
    name = f"p{p}_a{acc}_c{clk:g}"
    out = os.path.join(RUNS, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "ppa_top.v"), "w") as f:
        f.write(WRAPPER.format(p=p, acc=acc, hex=HEX))
    tcl = (TCL.replace("@OUT@", fwd(out)).replace("@RTL@", RTL)
              .replace("@FILES@", " ".join(RTL_FILES))
              .replace("@CLK@", f"{clk:g}").replace("@PART@", PART))
    with open(os.path.join(out, "run.tcl"), "w") as f:
        f.write(tcl)

    row = dict.fromkeys(FIELDS, "")
    row.update(name=name, P=p, ACC_W=acc, CLK_NS=clk, CYCLES=(32 // p) * 788 + 362)
    t0 = time.time()
    try:
        r = subprocess.run([VIVADO, "-mode", "batch", "-source", "run.tcl",
                            "-log", "vivado.log", "-nojournal"],
                           cwd=out, capture_output=True, text=True, timeout=3600)
        util  = open(os.path.join(out, "util.rpt")).read()
        power = open(os.path.join(out, "power.rpt")).read()
        wns   = float(open(os.path.join(out, "wns.txt")).read().strip())
        row["LUT"]  = grab(util, r"\|\s*(?:Slice|CLB) LUTs\*?\s*\|\s*(\d+)")
        row["FF"]   = grab(util, r"\|\s*(?:Slice|CLB) Registers\s*\|\s*(\d+)")
        row["BRAM"] = grab(util, r"\|\s*Block RAM Tile\s*\|\s*([\d.]+)")
        dsp         = grab(util, r"\|\s*DSPs\s*\|\s*(\d+)")
        row["DSP"]  = 0 if dsp is None else dsp
        row["POWER_W"]  = grab(power, r"Total On-Chip Power \(W\)\s*\|\s*([\d.]+)")
        row["WNS_NS"]   = wns
        row["FMAX_MHZ"] = round(1000.0 / (clk - wns), 1)
        missing = [k for k in ("LUT", "FF", "BRAM", "POWER_W") if row[k] is None]
        row["STATUS"] = "OK" if not missing else "PARSE_ERROR:" + "/".join(missing)
    except Exception as e:
        row["STATUS"] = "FAILED:" + str(e)[:80]
        print("   vivado output tail:", (locals().get("r").stdout[-400:] if "r" in locals() else ""))
    row["RUN_S"] = round(time.time() - t0)
    return row

def load_done():
    done = set()
    if os.path.exists(RESULTS):
        with open(RESULTS, newline="") as f:
            for row in csv.DictReader(f):
                if row["STATUS"] == "OK":
                    done.add(row["name"])
    return done

def append(row):
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)

if __name__ == "__main__":
    configs = TEST_CONFIGS if "--test" in sys.argv else list(itertools.product(LANES, ACC_W, CLK_NS))
    os.makedirs(RUNS, exist_ok=True)
    done = load_done()
    todo = [c for c in configs if f"p{c[0]}_a{c[1]}_c{c[2]:g}" not in done]
    print(f"{len(todo)} runs to do, {len(configs) - len(todo)} already done")
    for i, (p, acc, clk) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] P={p} ACC_W={acc} clock={clk:g} ns ...", flush=True)
        row = run_one(p, acc, clk)
        append(row)
        print(f"    {row['STATUS']} in {row['RUN_S']} s: LUT={row['LUT']} FF={row['FF']} "
              f"BRAM={row['BRAM']} WNS={row['WNS_NS']} power={row['POWER_W']}", flush=True)
    print("finished. results in ppa/results.csv")