import torch
import torch.nn.functional as F

def learn_temperature(logits_val, labels_val, init_T=1.0, lr=0.01, max_iter=500):
    device = torch.device("cpu")
    logits = torch.from_numpy(logits_val).to(device)
    labels = torch.from_numpy(labels_val).to(device)

    T = torch.tensor([init_T], requires_grad=True, device=device)
    optimizer = torch.optim.LBFGS([T], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        scaled_logits = logits / T
        loss = F.cross_entropy(scaled_logits, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return T.detach().item()

def apply_temperature(logits, T):
    logits_t = logits / T
    exps = np.exp(logits_t - logits_t.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)