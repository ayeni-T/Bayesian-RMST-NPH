"""Run one manifest task with checkpointing.

    python run_task52.py TASK_ID [--out results] [--max-blocks K]

Replicates are processed in blocks of 100; each block is written atomically to
<out>/task_XXXXX/block_YY.npz and skipped if already present, so a restarted task reproduces exactly
the same output.  A DONE file with the SHA-256 of every block is written at the end.
"""
import argparse, hashlib, json, os, resource, sys, time, traceback
import numpy as np
import cfg52 as C
import run52

HERE = os.path.dirname(os.path.abspath(__file__))


def load_task(tid):
    man = json.load(open(os.environ.get("QTEG_MANIFEST", os.path.join(HERE, "manifest.json"))))
    t = man["tasks"][tid]
    cell = (man["cells_main"] if t["group"] == "main" else man["cells_sens"])[t["cell"]]
    return man, t, cell


HI_PREC = ("pben", "pharm", "lcben", "_z18", "_zh", "tests_p", "tests_z")


def save_block(rows, path):
    """One float64 matrix for decision probabilities/statistics and one float32 matrix for the rest."""
    keys = sorted(set().union(*[r.keys() for r in rows]))
    k64 = [k for k in keys if any(h in k for h in HI_PREC) or k == "rep"]
    k32 = [k for k in keys if k not in k64]
    X64 = np.array([[float(r.get(k, np.nan)) for k in k64] for r in rows], dtype=np.float64)
    X32 = np.array([[float(r.get(k, np.nan)) for k in k32] for r in rows], dtype=np.float32)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, k64=np.array(k64), k32=np.array(k32), X64=X64, X32=X32)
    os.replace(tmp, path)


def load_block(path):
    z = np.load(path, allow_pickle=False); out = {}
    for kk, X in (("k64", "X64"), ("k32", "X32")):
        for i, k in enumerate(z[kk]):
            out[str(k)] = z[X][:, i].astype(np.float64)
    return out


def sha(path):
    """Content hash of a block (column names and values), excluding wall-clock timing columns."""
    blk = load_block(path); h = hashlib.sha256()
    for k in sorted(blk):
        if k.startswith("sec_"):
            continue
        h.update(k.encode()); h.update(np.ascontiguousarray(blk[k]).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", type=int); ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--max-blocks", type=int, default=None)
    a = ap.parse_args()
    man, t, cell = load_task(a.task)
    block = C.BLOCK
    if os.environ.get("QTEG_TEST_REPS"):                 # unit tests only
        t = dict(t, rep1=t["rep0"] + int(os.environ["QTEG_TEST_REPS"])); block = int(os.environ.get("QTEG_TEST_BLOCK", C.BLOCK))
    d = os.path.join(a.out, f"task_{a.task:05d}"); os.makedirs(d, exist_ok=True)
    json.dump(dict(task=t, cell=cell, protocol=man["protocol"], code_sha256=man["code_sha256"]),
              open(os.path.join(d, "task.json"), "w"), indent=1)
    blocks = list(range(t["rep0"], t["rep1"], block)); done_blocks = 0
    for b0 in blocks:
        path = os.path.join(d, f"block_{(b0 - t['rep0']) // block:02d}.npz")
        if os.path.exists(path):
            continue
        if a.max_blocks is not None and done_blocks >= a.max_blocks:
            print("stopping early (--max-blocks)"); return
        rows = []; t0 = time.time()
        for rep in range(b0, min(b0 + block, t["rep1"])):
            try:
                r = run52.analyse(cell, rep)
            except Exception:
                r = dict(rep=rep, crash=1); traceback.print_exc()
            rows.append(r)
        save_block(rows, path); done_blocks += 1
        print(f"task {a.task} block {b0}: {time.time() - t0:.0f}s, maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB", flush=True)
    files = sorted(f for f in os.listdir(d) if f.startswith("block_") and f.endswith(".npz") and ".tmp" not in f)
    if len(files) == len(blocks):
        json.dump({f: sha(os.path.join(d, f)) for f in files}, open(os.path.join(d, "DONE"), "w"), indent=1)
        print("task complete")


if __name__ == "__main__":
    main()
