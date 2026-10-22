METHODS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    r = METHODS[method](args.data_dir)
    out = {k: float(r[k]) for k in KEYS}
    if method == "extra_key":
        out["q13"] = 0.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method in ("negative_zero", "underflow_zero"):   # correct values, q12 a literal a float rounds to 0
            lit = "-1e-324" if method == "negative_zero" else "1e-400"
            fh.write("{" + ", ".join(f'"{k}": ' + (lit if k == "q12" else repr(out[k])) for k in KEYS) + "}")
        elif method == "duplicate_key":   # correct values, the q12 key written twice
            fh.write('{"q12": %r, ' % out["q12"] + ", ".join(f'"{k}": {out[k]!r}' for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
