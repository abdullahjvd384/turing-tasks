

def truth_record(spec, times, inst, cause, kind):
    K = next_generation(spec)
    lam, Aavg = stationary(spec)
    return {
        "decision_matrix": np.asarray(spec["B"], float).round(12).tolist(),
        # 12 decimals: identical on every LAPACK
        "reflexivity_index": round(float(np.max(np.abs(np.linalg.eigvals(K)))), 12),
        "endogenous_fraction": [float(np.isin(cause[inst == i], (2, 3)).mean()) for i in range(D)],
        "burst_probability": list(spec["burst"]["pi"]),
        "rho_trade_weighted": round(float(np.max(np.abs(np.linalg.eigvals(Aavg)))), 12),
        "burst_trade_share": [float((kind[inst == i] == 1).mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "burst": spec["burst"],
        "burst_size_mean": burst_mean(spec["burst"]), "burst_size_var": burst_var(spec["burst"]),
        "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
    }


def write_dataset(folder, times, inst, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        for t, r in zip(times, inst):
            fh.write(f"{t:.3f},{r}\n")


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    times, inst, cause, kind = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir).resolve()
    write_dataset(out, times, inst)
    rec = truth_record(spec, times, inst, cause, kind)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir).resolve()
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, inst, cause, kind = simulate(spec, np.random.default_rng(spec["seed"]))
        kind_, ds = name.split("/")
        if kind_ == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, inst)
            rec = dev_truth[ds] = truth_record(spec, times, inst, cause, kind)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, inst, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, inst, cause, kind)
        print(f"{name:18s} trades={rec['n_trades']:6d} R={rec['reflexivity_index']:.3f} "
              f"(trade-weighted {rec['rho_trade_weighted']:.3f}) f={np.round(rec['endogenous_fraction'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(Path(dev_truth_path).resolve(), "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = only = None; off = 0
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag); val = args[k + 1]; del args[k:k + 2]
            if flag == "--dev-truth":
                dev = val
            elif flag == "--only":
                only = val
            else:
                off = int(val)
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K]")
    if only:
        print(json.dumps(run_one(only, args[0], off))[:300])
    else:
        main(args[0], dev)
