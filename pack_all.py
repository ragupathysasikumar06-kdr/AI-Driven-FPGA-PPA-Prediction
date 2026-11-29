H = "hex/"
LANES = [1, 2, 4, 8, 16]      # P must divide 32 and be at most 16

def read_hex(name, bits):
    vals = []
    for line in open(H + name):
        line = line.strip()
        if not line:
            continue
        v = int(line, 16)
        if v >= 1 << (bits - 1):
            v -= 1 << bits
        vals.append(v)
    return vals

W1 = read_hex("w1.hex", 8)        # 32 neurons x 784 inputs, neuron-major
b1 = read_hex("b1.hex", 32)

for P in LANES:
    groups = 32 // P
    with open(H + f"w1_p{P}.hex", "w") as f:
        for g in range(groups):
            for i in range(784):
                word = 0
                for p in range(P):
                    word |= (W1[(g * P + p) * 784 + i] & 0xFF) << (8 * p)
                f.write(f"{word:0{2 * P}x}\n")
    with open(H + f"b1_p{P}.hex", "w") as f:
        for g in range(groups):
            word = 0
            for p in range(P):
                word |= (b1[g * P + p] & 0xFFFFFFFF) << (32 * p)
            f.write(f"{word:0{8 * P}x}\n")
    print(f"P={P}: {groups * 784} weight words, {groups} bias words")