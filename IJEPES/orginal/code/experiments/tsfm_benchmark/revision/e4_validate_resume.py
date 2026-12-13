"""Verify E4's epoch checkpoint continuation on tiny synthetic CPU batches."""
import copy
import argparse
import json
import time
import numpy as np
import torch
from e4_learning_curve import E4, UnivarLSTM, atomic_torch, atomic_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    # Same architecture, dropout and optimizer; tiny data makes this a state test.
    x = torch.randn(16, 168)
    y = torch.randn(16, 24)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
    model = UnivarLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    lossf = torch.nn.MSELoss()

    def epoch(m, o, loader):
        m.train()
        losses = []
        for xb, yb in loader:
            o.zero_grad()
            loss = lossf(m(xb), yb)
            loss.backward()
            o.step()
            losses.append(float(loss.detach()))
        return losses

    epoch(model, opt, dl)
    path = E4/f"validation/resume_state_threads{args.threads}.pt"
    atomic_torch(dict(state=model.state_dict(), optimizer=opt.state_dict(),
                      torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state()), path)
    continuous_losses = epoch(model, opt, dl)
    continuous_state = copy.deepcopy(model.state_dict())
    continuous_rng = torch.get_rng_state()
    # Fresh initialization deliberately consumes RNG, as in a resumed process.
    restored = UnivarLSTM()
    restored_opt = torch.optim.Adam(restored.parameters(), lr=0.001)
    restored_dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
    cp = torch.load(path, map_location="cpu", weights_only=False)
    restored.load_state_dict(cp["state"])
    restored_opt.load_state_dict(cp["optimizer"])
    torch.set_rng_state(cp["torch_rng"])
    np.random.set_state(cp["numpy_rng"])
    restored_losses = epoch(restored, restored_opt, restored_dl)
    equal = all(torch.equal(continuous_state[k],v) for k,v in restored.state_dict().items())
    max_diff = max(float(torch.max(torch.abs(continuous_state[k]-v))) for k,v in restored.state_dict().items())
    result = dict(status="passed" if equal else "failed", threads=args.threads,
                  parameter_count=sum(p.numel() for p in restored.parameters()),
                  continuous_losses=continuous_losses, resumed_losses=restored_losses,
                  parameters_bitwise_equal=equal, max_abs_parameter_difference=max_diff,
                  torch_rng_equal=torch.equal(continuous_rng, torch.get_rng_state()),
                  scope="epoch-boundary optimizer, DataLoader shuffle, dropout, and CPU RNG state continuation on synthetic data; not a scientific performance run")
    atomic_json(result,E4/f"validation/resume_check_threads{args.threads}.json")
    print(json.dumps(result,indent=2),flush=True)
    assert equal and continuous_losses == restored_losses and result["torch_rng_equal"]


if __name__ == "__main__":
    main()
