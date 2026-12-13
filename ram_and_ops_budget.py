"""Static batch-one MCU schedule and dependency-free algorithm checks."""
import math

FS, WIN, HOP, EDGE = 50, 256, 128, 64
GROUPS = ("Raw Noisy PPG", "Fixed Dual-Ref Causal NLMS", "Single-Ch NanoUNet",
          "3-Ch NanoMultimodalUNet", "Two-Stage Cascade (NLMS -> 4-Ch NanoMultimodalUNet)")
WIDTHS = (12, 16, 24, 32)
TAPS = 16


def nlms_kernel(raw, desired, a, b, fa, fb, output, history, weights, pos,
                mu=0.015, leak=0.999, epsilon=0.01):
    """Matched-band adaptation; synthesize the artifact BEFORE the final bandpass.
    Arrays or nested lists. Caller owns state across chunks. Also compiled by Numba.
    """
    taps = len(weights[0])
    for n in range(len(raw)):
        history[0][pos], history[1][pos] = a[n], b[n]
        history[2][pos], history[3][pos] = fa[n], fb[n]
        power, estimated, raw_estimated = epsilon, 0.0, 0.0
        for j in range(taps):
            i = (pos - j) % taps
            x, y = history[2][i], history[3][i]
            power += x*x + y*y
            estimated += weights[0][j]*x + weights[1][j]*y
            raw_estimated += weights[0][j]*history[0][i] + weights[1][j]*history[1][i]
        output[n] = raw[n] - raw_estimated
        step = mu * (desired[n] - estimated) / power
        for j in range(taps):
            i = (pos - j) % taps
            weights[0][j] = leak * weights[0][j] + step * history[2][i]
            weights[1][j] = leak * weights[1][j] + step * history[3][i]
        pos = (pos + 1) % taps
    return pos


def crop_starts(n):
    """Starts in a signal padded by EDGE on the left; last block may be truncated."""
    return range(0, n, HOP)


class Arena:
    """16-byte aligned, first-fit. Each operation allocates its output before freeing inputs."""
    def __init__(self, item_bytes):
        self.item_bytes = item_bytes
        self.slots = {}
        self.peak = 0

    def alloc(self, name, elements):
        assert name not in self.slots
        size = ((elements * self.item_bytes + 15) // 16) * 16
        start = 0
        for left, right in sorted(self.slots.values()):
            if start + size <= left:
                break
            start = right
        self.slots[name] = (start, start + size)
        self.peak = max(self.peak, start + size)

    def free(self, *names):
        for name in names:
            del self.slots[name]


def architecture(in_ch=3, old=False):
    """MACs count learned convolution dot products only. BN/ReLU folded/in place.
    New decoder projects at low rate, upsamples, then adds skip in place.
    Reflection uses indexed loads, no padded copy or kernel im2col workspace.
    """
    widths = (16, 24, 32, 48) if old else WIDTHS
    length, kernel = (512, 7) if old else (WIN, 5)
    storage = Arena(4 if old else 1)
    storage.alloc("input", length * in_ch)
    rows, skips = [], []

    def op(name, inputs, keep, ch, n, weights=0, biases=0, bn=0, macs=0):
        storage.alloc(name, ch * n)
        storage.free(*(x for x in inputs if x not in keep and (old or x != "input")))
        rows.append((name, weights + biases + 2*bn, macs, storage.peak,
                     weights, biases, bn))
        return name

    def block(name, source, cin, cout, n):
        for i in (1, 2):
            dw = cin * kernel
            source = op(f"{name}.dw{i}", [source], (), cin, n, weights=dw, macs=n*dw)
            pw = cin * cout
            source = op(f"{name}.pw{i}+BN", [source], (), cout, n, weights=pw,
                        bn=cout, macs=n*pw)
            cin = cout
        return source

    src, cin = "input", in_ch
    for level, cout in enumerate(widths[:3], 1):
        src = block(f"e{level}", src, cin, cout, length)
        skips.append((src, cout, length))
        length //= 2
        src = op(f"pool{level}", [src], [src], cout, length)
        cin = cout
    deep = widths[3]
    src = block("b1", src, cin, deep, length)
    src = block("b2", src, deep, deep, length)
    cin = deep
    for level, (skip, cout, n) in reversed(list(enumerate(skips, 1))):
        if old:
            w = 2 * cin * cout
            src = op(f"up{level}.transpose", [src], (), cout, n,
                     weights=w, biases=cout, macs=(n//2)*w)
            src = op(f"d{level}.cat", [src, skip], (), 2*cout, n)
            dcin = 2*cout
        else:
            w = cin * cout
            src = op(f"up{level}.project", [src], (), cout, n//2, weights=w, macs=n//2*w)
            src = op(f"up{level}.nearest", [src], (), cout, n)
            storage.free(skip)  # add into upsample output, then release skip
            dcin = cout
        src = block(f"d{level}", src, dcin, cout, n)
        cin = cout
    op("out", [src], (), 1, n, weights=cin, biases=1, macs=n*cin)
    if not old:
        storage.free("input")  # Output adds one input channel in place.
    params = sum(row[1] for row in rows)
    macs = sum(row[2] for row in rows)
    weights = sum(row[4] for row in rows)
    # Each folded BN creates one bias per pointwise output; BN running stats disappear.
    biases = sum(row[5]+row[6] for row in rows)
    return dict(rows=rows, params=params, macs=macs, arena=storage.peak,
                skip_bytes=[ch*n*storage.item_bytes for _, ch, n in skips],
                fp32_flash=4*(weights+biases), int8_flash=weights+4*biases)


def self_check():
    for n in (1, 63, 127, 128, 129, 255, 256, 257, 713):
        source = list(range(n))
        # Endpoint values cannot enter any emitted center.
        padded = [-1]*EDGE + source + [-1]*WIN
        reconstructed = []
        for start in crop_starts(n):
            window = padded[start:start+WIN]
            reconstructed.extend(window[EDGE:EDGE+HOP])
        assert reconstructed[:n] == source
    assert len(set(GROUPS)) == 5 and len(GROUPS[2:]) == 3
    assert all(8500 <= architecture(c)["params"] <= 11000 for c in (1, 3, 4))
    assert all(architecture(c)["arena"] < 15000 for c in (1, 3, 4))
    assert sum(architecture(old=True)["skip_bytes"]) > 70*1024
    # Independent frequencies, repeatable narrowband components; tests the adaptive kernel.
    n = 3500
    phase = [2*math.pi*i/FS for i in range(n)]
    clean = [0.6*math.sin(1.19*t) + 0.2*math.sin(2.38*t) for t in phase]
    a = [math.sin(0.73*t) for t in phase]
    b = [math.sin(2.63*t+0.22*math.sin(0.33*t)) for t in phase]
    raw = [c+0.85*x+1.1*y for c,x,y in zip(clean,a,b)]
    history = [[0.0]*TAPS for _ in range(4)]
    weights = [[0.0]*TAPS for _ in range(2)]
    out = [0.0]*n
    nlms_kernel(raw, raw, a, b, a, b, out, history, weights, 0)
    def errors(s):
        values = [abs(x-y) for x,y in zip(s[500:],clean[500:])]
        return sum(x*x for x in values)/len(values), sum(values)/len(values)
    mse0, mae0 = errors(raw)
    mse1, mae1 = errors(out)
    assert all(map(math.isfinite, out)) and mse1 < 0.4*mse0 and mae1 < 0.6*mae0
    print(f"NLMS kernel | MSE {mse0:.6f} -> {mse1:.6f} | MAE {mae0:.6f} -> {mae1:.6f}")
    print("PASS: crop 9 lengths, NLMS convergence, 5 groups, parameter and RAM bounds")


def print_budget():
    designs = [("old/3", architecture(old=True))] + [(f"new/{c}", architecture(c)) for c in (1,3,4)]
    print("Per operation: name : trainable params / conv MACs / cumulative arena high-water B")
    for i in (0,1):  # Encoder, bottleneck and decoder details for both topologies.
        name, info = designs[i]
        print(name + (" (single-channel example; input-dependent layers below)" if i else ""))
        for layer, p, m, peak, *_ in info["rows"]:
            print(f"  {layer:<17} {p:>5} / {m:>8} / {peak:>6}")
    for name, info in designs[2:]:
        print(name, "input-dependent layers", [(r[0],r[1],r[2]) for r in info["rows"][:2]])
    print("design | params | folded FP32 B | INT8 weights+i32 biases B | skip B | arena B | MAC | ms@2 cycles/MAC | duty/2s")
    for name, v in designs:
        ms = v["macs"]*2/64000
        print(f"{name} | {v['params']} | {v['fp32_flash']} | {v['int8_flash']} | "
              f"{'+'.join(map(str,v['skip_bytes']))} | {v['arena']} | {v['macs']} | {ms:.2f} | {ms/20:.2f}%")
    print("Old arena FP32; new arena INT8. Flash excludes requant tables, code and alignment.")
    print("Timing is a scenario at 64 MHz; data movement, indexed padding, DSP and ISR overhead excluded.")


if __name__ == "__main__":
    print_budget()
    self_check()

