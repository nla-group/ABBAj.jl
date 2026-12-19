"""Offline conversion of a trusted fABBA v1 codebook. Never open untrusted pickles."""
import argparse
import json
from pathlib import Path
import pickle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--trusted", action="store_true",
                   help="I trust the source and understand that unpickling can execute code")
    args = p.parse_args()
    if not args.trusted:
        p.error("only use --trusted for files you created or independently trust")
    from fABBA import Model
    with args.source.open("rb") as f:
        obj = pickle.load(f)
    model = getattr(obj, "parameters", obj)
    if isinstance(model, Model):
        model = model.to_dict()
    if not isinstance(model, dict) or model.get("schema_version") != 1:
        p.error("expected a single-series fABBA Model, fitted estimator or v1 dictionary")
    verified = Model.from_dict(model).to_dict()
    data = json.dumps(verified, ensure_ascii=False, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(data)


if __name__ == "__main__":
    main()
