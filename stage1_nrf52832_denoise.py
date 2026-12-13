"""BIDMC Stage 1. CLI and Colab share the same functions. Waveforms are FP32."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from ram_and_ops_budget import (EDGE, FS, GROUPS, HOP, TAPS, WIDTHS, WIN,
                                architecture, crop_starts, nlms_kernel)

try:
    from numba import njit
    _adaptive = njit(nlms_kernel)
except ImportError:  # Pure Python fallback is adequate for the small smoke test.
    _adaptive = nlms_kernel

# N=4 lowpass prototype -> eighth-order digital bandpass, four SOS.
BP = signal.butter(4, (0.5, 8.0), btype="bandpass", fs=FS, output="sos")
LP = signal.butter(4, 0.45, btype="lowpass", fs=FS, output="sos")
WARM = 512
CONTEXT = WIN + 2*EDGE
FIR = 2 * signal.firwin(101, 22.5, fs=250.0, window=("kaiser", 7.0))


def resample_bidmc(x):
    """Causal 125->50 rational FIR. Both label and simulated sensors share its delay."""
    return signal.upfirdn(FIR, x, up=2, down=5)[:(len(x)*2+4)//5]


def decimate_watch_100hz(x):
    """Aligned complete pairs at 100 Hz. Retain any odd final input for the next call."""
    x = np.asarray(x)
    return (x[0:len(x)//2*2:2] + x[1::2].astype(np.float64))*0.5


def export_cmsis_sos(sos=BP):
    coeff = np.asarray(sos) / np.asarray(sos)[:, 3:4]
    rows = coeff[:, [0, 1, 2, 4, 5]].copy()
    rows[:, 3:] *= -1
    lines = [", ".join(f"{float(v):.9e}f" for v in row) for row in rows.astype("f4")]
    return ("#pragma once\n#include \"arm_math.h\"\n"
            f"#define PPG_BP_STAGES {len(rows)}\n"
            "/* b0,b1,b2,-a1,-a2; allocate 2*PPG_BP_STAGES float32_t states per stream. */\n"
            "static const float32_t ppg_bp[5*PPG_BP_STAGES] = {\n    "
            + ",\n    ".join(lines) + "\n};\n")


def load_records(local_dir=None, smoke=False):
    """Fail on missing subjects. Filter continuous finite runs before drawing windows."""
    records = {}
    for rid in range(1, 54):
        if smoke:
            t = np.arange(3300)/125
            phi = 2*np.pi*(1.12+rid/160)*t
            raw = np.sin(phi) + 0.28*np.sin(2*phi-0.7) + 0.12*np.sin(3*phi+0.1)
        else:
            import wfdb
            name = f"bidmc{rid:02d}"
            source = str(Path(local_dir)/name) if local_dir else name
            opts = {} if local_dir else {"pn_dir": "bidmc/1.0.0"}
            header = wfdb.rdheader(source, **opts)
            channels = [i for i, label in enumerate(header.sig_name) if "PLETH" in label.upper()]
            if len(channels) != 1 or header.fs != 125:
                raise ValueError(f"{name}: expected one 125 Hz PLETH channel, found {header.sig_name}, {header.fs}")
            raw = wfdb.rdrecord(source, channels=channels, **opts).p_signal[:, 0]
        valid = np.diff(np.r_[False, np.isfinite(raw), False].astype(int))
        runs = []
        for left, right in zip(np.flatnonzero(valid == 1), np.flatnonzero(valid == -1)):
            base = resample_bidmc(raw[left:right] - raw[left])
            if len(base) >= WARM + CONTEXT:
                clean = signal.sosfilt(BP, base)
                runs.append((base.astype("f4"), clean.astype("f4")))
        if not runs:
            raise ValueError(f"bidmc{rid:02d}: no continuous usable PLETH interval")
        records[rid] = runs
    # Fit a common amplitude unit using development subjects only. No per-window oracle.
    scale = float(np.median([np.std(clean[WARM:]) for rid in range(1,41)
                             for _, clean in records[rid]]))
    if scale <= 1e-7:
        raise ValueError("Development calibration has zero PPG scale")
    for runs in records.values():
        for base, clean in runs:
            base /= scale
            clean /= scale
    return records, scale


def nlms_dual_causal(noisy, ref_static, ref_dynamic, state=None, *, return_state=False,
                     mu=0.015, leak=0.999):
    """Initialize once per continuous stream or use real preceding samples as warm-up.
    Returns the bandpassed residual. Supply the returned state to process another chunk.
    """
    raw, a, b = (np.asarray(x, dtype=np.float64) for x in (noisy, ref_static, ref_dynamic))
    if raw.ndim != 1 or a.shape != raw.shape or b.shape != raw.shape or not len(raw):
        raise ValueError("Expected three nonempty aligned 1-D streams")
    if state is None:
        state = dict(zi=np.zeros((4,len(BP),2)), hist=np.zeros((4,TAPS)),
                     weights=np.zeros((2,TAPS)), pos=0)
    filtered = []
    for i, x in enumerate((raw,a,b)):
        out, state["zi"][i] = signal.sosfilt(BP, x, zi=state["zi"][i])
        filtered.append(out)
    error = np.empty_like(raw)
    state["pos"] = _adaptive(raw, filtered[0], a, b, filtered[1], filtered[2],
                             error, state["hist"], state["weights"], state["pos"], mu, leak, 0.01)
    y, state["zi"][3] = signal.sosfilt(BP, error, zi=state["zi"][3])
    y = y.astype("f4")
    return (y, state) if return_state else y


def simulate(base, rng, training):
    """Generate a continuous three-sensor episode, including the actual lead-in."""
    t = np.arange(len(base))/FS
    n = len(t)
    f0, f1 = rng.uniform(0.8, 2.8, 2)
    phase = 2*np.pi*(f0*t + 0.5*(f1-f0)*t*t/t[-1]) + rng.uniform(0,2*np.pi)
    pressure_phase = 2*np.pi*rng.uniform(0.08,0.38)*t + rng.uniform(0,2*np.pi)
    pressure = np.sin(pressure_phase)
    burst_center = rng.uniform(t[WARM], t[-1])
    burst = np.exp(-0.5*((t-burst_center)/rng.uniform(0.12,0.7))**2)
    envelope = rng.uniform(0.35,1.1) + burst*rng.uniform(0.8,2.2)
    harmonic = rng.uniform(0.15,0.45)
    def motion(shift):
        return envelope*(np.sin(phase+shift) + harmonic*np.sin(2*(phase+shift)+0.4))
    # Raw optical artifact and vibration sensor see related motion with different phase responses.
    artifact = signal.sosfilt(BP, motion(0.0))
    gain = 1.0 - rng.uniform(0.15,0.65)*(1+pressure)/2
    noisy = gain*base + rng.uniform(0.4,1.3)*pressure + artifact + rng.normal(0,0.12,n)
    static = signal.sosfilt(LP, np.sin(pressure_phase+rng.uniform(-0.32,0.32))+rng.normal(0,0.12,n))
    dynamic = signal.sosfilt(BP, motion(rng.uniform(-0.5,0.5))+rng.normal(0,0.15,n))
    if training and rng.rand() < 0.10:
        failed = static if rng.rand() < 0.5 else dynamic
        failed[:] = 0 if rng.rand() < 0.5 else rng.normal(0,2.0,n)
    residual = nlms_dual_causal(noisy, static, dynamic)
    optical = signal.sosfilt(BP, noisy)
    return np.stack((optical, residual, static, dynamic))[:, WARM:].astype("f4")


class MultimodalPPGDataset(Dataset):
    """Cache one realization per episode. Test idx always maps to RandomState(idx+10000).
    Feature bank is [Ch0, NLMS(Ch0,Ch1,Ch2), Ch1, Ch2]; select_channels exposes 1/3/4 inputs.
    A 384-point context permits two adjacent real centers to cover a full 256-point score.
    """
    def __init__(self, records, ids, training, seed=2026, limit_per_id=None, validation=False):
        features, targets, self.subjects = [], [], []
        for rid in ids:
            count = 0
            for base, clean in records[rid]:
                for s in range(WARM, len(base)-CONTEXT+1, HOP):
                    target = clean[s+EDGE:s+EDGE+WIN]
                    if target.std() < 1e-4:
                        continue
                    idx = len(features)
                    if training:
                        rng = np.random.RandomState((seed + 100000 + idx) % 2**32)
                    elif validation:
                        rng = np.random.RandomState(idx + 2000000)
                    else:
                        rng = np.random.RandomState(idx + 10000)
                    features.append(simulate(base[s-WARM:s+CONTEXT], rng, training))
                    targets.append(target[None,:])
                    self.subjects.append(rid)
                    count += 1
                    if count == limit_per_id:
                        break
                if count == limit_per_id:
                    break
            if not count:
                raise ValueError(f"Subject {rid} has no scoreable windows")
        self.x = torch.from_numpy(np.stack(features))
        self.y = torch.from_numpy(np.stack(targets))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def prepare_data(local_dir=None, smoke=False, seed=2026):
    records, scale = load_records(local_dir, smoke)
    limit = 1 if smoke else None
    train = MultimodalPPGDataset(records, range(1,45), True, seed, limit)
    valid = MultimodalPPGDataset(records, range(41,45), False, seed, limit, validation=True)
    test = MultimodalPPGDataset(records, range(45,54), False, seed, limit)
    print(f"Windows: full train {len(train)}, epoch-selection validation {len(valid)}, final test {len(test)}")
    return train, valid, test, scale


# MODEL
class DSConvBlock(nn.Sequential):
    def __init__(self, cin, cout, dilation=1):
        ops = []
        for src in (cin, cout):
            ops.extend([nn.Conv1d(src, src, 5, groups=src, padding=2*dilation,
                                  padding_mode="reflect", dilation=dilation, bias=False),
                        nn.Conv1d(src, cout, 1, bias=False), nn.BatchNorm1d(cout), nn.ReLU()])
        super().__init__(*ops)


class NanoMultimodalUNet(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        if in_channels not in (1,3,4):
            raise ValueError("Expected 1, 3 or 4 input channels")
        a,b,c,d = WIDTHS
        self.enc = nn.ModuleList([DSConvBlock(in_channels,a), DSConvBlock(a,b), DSConvBlock(b,c)])
        self.pool = nn.MaxPool1d(2)
        self.bridge = nn.Sequential(DSConvBlock(c,d,2), DSConvBlock(d,d,4))
        self.project = nn.ModuleList(nn.Conv1d(i,o,1,bias=False) for i,o in ((d,c),(c,b),(b,a)))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec = nn.ModuleList(DSConvBlock(o,o) for o in (c,b,a))
        self.output = nn.Conv1d(a,1,1)
        self.base_channel = 1 if in_channels == 4 else 0
        # Learn a correction to the optical or NLMS input; start from that waveform.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        baseline = x[:,self.base_channel:self.base_channel+1]
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for project, dec, skip in zip(self.project,self.dec,reversed(skips)):
            x = dec(self.up(project(x)) + skip)
        return baseline + self.output(x)


def morphology_hybrid_loss(pred, target, center=True):
    if center:
        pred, target = pred[..., EDGE:EDGE+HOP], target[..., EDGE:EDGE+HOP]
    p, t = pred-pred.mean(-1,keepdim=True), target-target.mean(-1,keepdim=True)
    r = F.cosine_similarity(p, t, dim=-1, eps=1e-6)
    return (F.l1_loss(pred,target)
            + 0.1*F.l1_loss(torch.fft.rfft(pred).abs(), torch.fft.rfft(target).abs())
            + 0.3*F.l1_loss(pred.diff(), target.diff()) + 0.2*(1-r).mean())


def select_channels(bank, channels):
    if channels == 1:
        return bank[:, :1]
    if channels == 3:
        return bank[:, (0,2,3)]
    if channels == 4:
        return bank
    raise ValueError(channels)


@torch.no_grad()
def infer_overlap_center_crop(model, stream, *, has_context=False):
    """Input [batch,ch,time]. Default endpoint replication retains arbitrary stream length.
    With real side context of 64 samples, emit only the interior (no artificial ends).
    The offline helper batches windows across streams; MCU can evaluate each separately.
    """
    model.eval()
    n = stream.shape[-1] - (2*EDGE if has_context else 0)
    if n < 1:
        raise ValueError("Empty output interval")
    extra = (-n) % HOP
    padded = F.pad(stream, (0,extra) if has_context else (EDGE,EDGE+extra), mode="replicate")
    blocks = []
    for start in crop_starts(n):
        frame = padded[...,start:start+WIN]
        blocks.append(model(frame)[...,EDGE:EDGE+HOP])
    return torch.cat(blocks, dim=-1)[...,:n]


# EXPERIMENT
def loader(data, batch, shuffle=False, seed=0):
    return DataLoader(data, batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def fit(ch, data, validation, epochs, batch, device, seed):
    torch.manual_seed(seed)
    net = NanoMultimodalUNet(ch).to(device)
    assert sum(p.numel() for p in net.parameters()) == architecture(ch)["params"]
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    best_loss, best_epoch = math.inf, 0
    for epoch in range(1,epochs+1):
        net.train()
        for bank, clean in loader(data,batch,True,seed+epoch):
            x = select_channels(bank,ch)[...,EDGE:EDGE+WIN].to(device)
            opt.zero_grad(set_to_none=True)
            loss = morphology_hybrid_loss(net(x), clean.to(device))
            loss.backward()
            opt.step()
        if validation is not None:
            net.eval()
            val = 0.0
            with torch.no_grad():
                for bank, clean in loader(validation,batch):
                    x = select_channels(bank,ch)[...,EDGE:EDGE+WIN].to(device)
                    val += morphology_hybrid_loss(net(x),clean.to(device)).item()*len(x)
            val /= len(validation)
            if val < best_loss:
                best_loss, best_epoch = val, epoch
            print(f"{ch}ch epoch {epoch}/{epochs} validation {val:.4f}")
    if validation is not None and best_epoch == 0:
        raise ValueError("Nonfinite validation loss")
    return net.eval(), best_epoch


def train_models(train, valid, epochs, batch, device, seed):
    development = Subset(train,[i for i,r in enumerate(train.subjects) if r <= 40])
    models, chosen = {}, {}
    for ch in (1,3,4):
        _, best = fit(ch,development,valid,epochs,batch,device,seed)
        print(f"Refit {ch}ch on subjects 01-44 for {best} epoch(s)")
        models[ch], _ = fit(ch,train,None,best,batch,device,seed)
        chosen[ch] = best
    return models, chosen


def pulse_rate(x):
    """Pulse-rate proxy measured against identically processed BIDMC PLETH."""
    peaks,_ = signal.find_peaks(x, distance=int(0.32*FS), prominence=max(0.08,0.35*x.std()))
    return 60*FS/np.mean(np.diff(peaks)) if len(peaks) >= 2 else np.nan


def correlation(p,t):
    p, t = p-p.mean(), t-t.mean()
    denominator = np.linalg.norm(p)*np.linalg.norm(t)
    return float(p.dot(t)/denominator) if denominator > 1e-10 else 0.0


def evaluate(models, test, batch, device):
    values = [[] for _ in GROUPS]
    hr_errors = [[] for _ in GROUPS]
    available_errors = [[] for _ in GROUPS]
    hr_valid = np.zeros(5,dtype=int)
    hr_target_count = 0
    sample = {}
    for bank, target in loader(test,batch):
        mid = bank[...,EDGE:EDGE+WIN]
        pred = [mid[:,0].numpy(), mid[:,1].numpy()]
        for ch in (1,3,4):
            x = select_channels(bank,ch).to(device)
            pred.append(infer_overlap_center_crop(models[ch],x,has_context=True)[:,0].cpu().numpy())
        truth = target[:,0].numpy()
        if not sample:
            with torch.no_grad():
                direct = models[4](mid[:1].to(device))[0,0].cpu().numpy()
            sample = dict(clean=truth[0], refs=mid[0,2:].numpy(), pred=[p[0] for p in pred], direct=direct)
        for j,t in enumerate(truth):
            ht = pulse_rate(t)
            rates = np.array([pulse_rate(p[j]) for p in pred])
            if np.isfinite(ht):
                hr_target_count += 1
                hr_valid += np.isfinite(rates)
                for errors,h in zip(available_errors,rates):
                    if np.isfinite(h):
                        errors.append(abs(float(h-ht)))
                if np.isfinite(rates).all():  # Same denominator for all five MAEs.
                    for errors,h in zip(hr_errors,rates):
                        errors.append(abs(float(h-ht)))
            raw_mse = np.mean((t-pred[0][j])**2)
            for bucket,p in zip(values,pred):
                y = p[j]
                bucket.append((correlation(y,t),correlation(np.diff(y),np.diff(t)),
                               np.abs(y-t).mean(),10*np.log10((raw_mse+1e-10)/(np.mean((y-t)**2)+1e-10))))
    rows = []
    for i,(name,ch) in enumerate(zip(GROUPS,(0,0,1,3,4))):
        metrics = np.mean(values[i], axis=0)
        hw = architecture(ch) if ch else {"params":0,"arena":0}
        rows.append(dict(method=name,params=hw["params"],int8_nn_arena_KiB=hw["arena"]/1024,
                         hr_mae_bpm=float(np.mean(hr_errors[i])) if hr_errors[i] else None,
                         hr_mae_available_bpm=float(np.mean(available_errors[i])) if available_errors[i] else None,
                         hr_common_n=len(hr_errors[i]),hr_valid_n=int(hr_valid[i]),hr_target_n=hr_target_count,
                         n=len(values[i]),pearson=float(metrics[0]),derivative_r=float(metrics[1]),
                         waveform_l1=float(metrics[2]),snr_gain_db=float(metrics[3])))
    return rows, sample


def print_table(rows):
    print("| Group | Params | INT8 Peak RAM (KiB, NN) | HR MAE (BPM) | Pearson r | 1st-Deriv r | Waveform L1 | SNR Gain (dB) | HR valid/common |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        hr = "NA" if r["hr_mae_bpm"] is None else f"{r['hr_mae_bpm']:.3f}"
        print(f"| {r['method']} | {r['params']} | {r['int8_nn_arena_KiB']:.2f} | {hr} | "
              f"{r['pearson']:.3f} | {r['derivative_r']:.3f} | {r['waveform_l1']:.3f} | "
              f"{r['snr_gain_db']:.3f} | {r['hr_valid_n']}/{r['hr_common_n']} |")


def plot_sample(sample, folder, show=False):
    import matplotlib.pyplot as plt
    t = np.arange(WIN)/FS
    fig, axes = plt.subplots(3,1,sharex=True, figsize=(12,8),constrained_layout=True)
    for ref,label in zip(sample["refs"],("Static pressure","Dynamic vibration")):
        axes[0].plot(t,ref,label=label)
    axes[0].set_title("Test Sample #0 | synchronous reference channels")
    for i,color,label in ((0,"0.7","Raw"),(1,"#2379aa","NLMS"),(3,"#cb6b13","3-Ch"),(4,"#ac3e6c","Cascade")):
        axes[1].plot(t,sample["pred"][i],label=label,color=color,alpha=0.85)
    axes[1].plot(t,sample["clean"],color="black",linestyle="--",label="Clean target")
    axes[2].plot(t,sample["clean"],"k--",label="Clean target")
    axes[2].plot(t,sample["direct"],label="Single 256-point window")
    axes[2].plot(t,sample["pred"][4],label="Stitched centers")
    axes[2].axvline(HOP/FS,color="0.6",linestyle=":",label="Join")
    for ax in axes:
        ax.legend(ncol=3)
        ax.set_ylabel("Scaled amplitude")
    axes[2].set_xlabel("Time (s)")
    fig.savefig(folder/"test_sample_0.png",dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def smoke_checks(test):
    # Count convolution calls on the actual PyTorch graph as an independent budget check.
    for ch in (1,3,4):
        net = NanoMultimodalUNet(ch).eval()
        macs = []
        def count_mac(layer, inputs, out):
            macs.append(out.shape[-1]*layer.weight.numel())
        for layer in net.modules():
            if isinstance(layer, nn.Conv1d):
                layer.register_forward_hook(count_mac)
        with torch.no_grad():
            assert net(torch.zeros(1,ch,WIN)).shape == (1,1,WIN)
        assert sum(macs) == architecture(ch)["macs"]
        assert sum(p.numel() for p in net.parameters()) == architecture(ch)["params"]
    bank = test.x[0].numpy()
    args = (bank[0],bank[2],bank[3])
    whole = nlms_dual_causal(*args)
    first, state = nlms_dual_causal(*(v[:101] for v in args),return_state=True)
    tail = nlms_dual_causal(*(v[101:] for v in args),state)
    np.testing.assert_allclose(np.r_[first,tail],whole,atol=1e-6)
    x = torch.arange(263,dtype=torch.float32).view(1,1,-1)
    assert torch.equal(infer_overlap_center_crop(nn.Identity(),x),x)
    impulse = np.zeros(140)
    impulse[90] = 1
    assert not resample_bidmc(impulse)[:36].any()
    # Parse the actual exported C literals and run a CMSIS-style DF2T impulse response.
    import re
    coeff = np.array(re.findall(r"(-?\d\.\d+e[+-]\d+)f",export_cmsis_sos()),dtype="f4").reshape(-1,5)
    states = np.zeros((len(coeff),2),"f4")
    y = []
    for value in impulse:
        for k,(b0,b1,b2,a1,a2) in enumerate(coeff):
            v = b0*value + states[k,0]
            states[k] = b1*value+a1*v+states[k,1], b2*value+a2*v
            value = v
        y.append(value)
    np.testing.assert_allclose(y,signal.sosfilt(BP,impulse),atol=2e-6)
    print("PASS: graph parameters/MACs, chunked NLMS, center-crop, causal resampling, CMSIS DF2T impulse")


def save_results(folder, models, chosen, rows, scale, seed, smoke):
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict={k:v.cpu() for k,v in models[4].state_dict().items()}, in_channels=4, fs=FS, win=WIN,
                    input_order=["optical","nlms","static","dynamic"], scale=scale,
                    epoch=chosen[4], smoke=smoke),folder/"v2_cascade_nano_unet_50hz.pth")
    report = dict(dataset="synthetic smoke" if smoke else "BIDMC 1.0.0 PLETH + synthetic artifacts",
                  seed=seed, test_seed="idx + 10000", development="01-40", validation="41-44",
                  final_train="01-44", test="45-53", fs=FS, win=WIN, stride=HOP, scale=scale,
                  selected_epochs=chosen, rows=rows, evaluation_precision="FP32",
                  ram_scope="scheduled INT8 neural activations only; batch one")
    (folder/"ablation_report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    (folder/"ppg_bandpass_50hz.h").write_text(export_cmsis_sos(),encoding="utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke-test",action="store_true",help="Synthetic offline end-to-end check")
    cli.add_argument("--data-dir",type=Path,help="Directory containing WFDB bidmcXX.hea/.dat")
    cli.add_argument("--output-dir",type=Path)
    cli.add_argument("--epochs",type=int,default=15)
    cli.add_argument("--batch-size",type=int,default=96)
    cli.add_argument("--seed",type=int,default=2026)
    args = cli.parse_args()
    if args.epochs<1 or args.batch_size<1:
        cli.error("epochs and batch-size must be positive")
    torch.set_num_threads(min(torch.get_num_threads(),4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = args.output_dir or (Path(__file__).resolve().parent /
                                 ("stage1_smoke" if args.smoke_test else "stage1_results"))
    train,valid,test,scale = prepare_data(args.data_dir,args.smoke_test,args.seed)
    if args.smoke_test:
        smoke_checks(test)
    models,chosen = train_models(train,valid,1 if args.smoke_test else args.epochs,
                                 args.batch_size,device,args.seed)
    rows,sample = evaluate(models,test,args.batch_size,device)
    print_table(rows)
    save_results(folder,models,chosen,rows,scale,args.seed,args.smoke_test)
    plot_sample(sample,folder)
    print("Outputs:",folder.resolve())


if __name__ == "__main__":
    main()

