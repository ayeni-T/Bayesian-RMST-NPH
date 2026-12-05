"""Registration (readiness gate): master entropy, final manifest and REGISTRATION.json with hashes.

    python register52.py           # run once, after the timing pilot and before the main simulation
REGISTRATION.json records the protocol version and the code and environment hashes before the main simulation.
"""
import glob, hashlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.pop("QTEG_ENTROPY_FILE", None)
import manifest52  # noqa: E402

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if not os.path.exists(os.path.join(HERE, "master_entropy.json")):
    manifest52.set_entropy()
manifest52.MANIFEST = os.path.join(HERE, "manifest.json"); manifest52.build()
man = json.load(open(manifest52.MANIFEST))
files = sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.sh"))
               + glob.glob(os.path.join(HERE, "*.slurm")) + glob.glob(os.path.join(HERE, "truth_*.json")))
proto = sorted(glob.glob(os.path.join(HERE, "protocol*.pdf")))
try:
    env = subprocess.run(["conda", "list", "--export"], capture_output=True, text=True, timeout=120).stdout
except Exception:
    env = ""
open(os.path.join(HERE, "environment_export.txt"), "w").write(env)
reg = dict(protocol_version=man["protocol"], registered=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           master_entropy=json.load(open(os.path.join(HERE, "master_entropy.json")))["entropy"],
           code_sha256=man["code_sha256"], manifest_sha256=sha(manifest52.MANIFEST),
           files={os.path.basename(f): sha(f) for f in files},
           protocol_files={os.path.basename(f): sha(f) for f in proto},
           python=man["python"], numpy=man["numpy"], scipy=man["scipy"],
           environment_sha256=hashlib.sha256(env.encode()).hexdigest(),
           n_tasks_main=man["n_tasks_main"], n_tasks_sens=man["n_tasks_sens"], n_trials_main=man["n_trials_main"])
json.dump(reg, open(os.path.join(HERE, "REGISTRATION.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in reg.items() if k != "files"}, indent=1))
if not proto:
    print("NOTE: no protocol*.pdf found; export the v5.2.1 protocol to PDF, place it here and rerun to record its hash.")
