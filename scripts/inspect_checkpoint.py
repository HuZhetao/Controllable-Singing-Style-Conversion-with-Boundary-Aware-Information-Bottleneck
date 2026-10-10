"""Print architecture hints from a local conversion checkpoint."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    import torch
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    for key in ("pre.weight", "emb_g.weight", "ph_emb.weight", "note_emb.weight", "tec_emb.weight"):
        print(f"{key}: {list(state[key].shape) if key in state else 'missing'}")
    if "pre.weight" in state:
        print(f"Required model.ssl_dim: {state['pre.weight'].shape[1]}")
    if "emb_g.weight" in state:
        print(f"Required model.n_speakers: {state['emb_g.weight'].shape[0]}")


if __name__ == "__main__":
    main()
