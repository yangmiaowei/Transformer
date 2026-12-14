import time

from train.state import TrainState


def run_epoch(
    data_iter,
    model,
    loss_compute,
    optimizer=None,
    scheduler=None,
    mode="train",
    accum_iter=1,
    train_state=None,
):
    """Train a single epoch"""
    if train_state is None:
        train_state = TrainState()

    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    n_accum = 0
    window_tokens = 0
    i = -1
    for i, batch in enumerate(data_iter):
        out = model.forward(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        ntokens = batch.ntokens.item() if hasattr(batch.ntokens, "item") else batch.ntokens
        loss, loss_node = loss_compute(out, batch.tgt_y)
        if mode == "train" or mode == "train+log":
            loss_node.backward()
            window_tokens += ntokens
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            train_state.tokens += ntokens
            if (i + 1) % accum_iter == 0:
                _step_on_token_mean(model, optimizer, scheduler, window_tokens)
                window_tokens = 0
                n_accum += 1
                train_state.accum_step += 1

        total_loss += float(loss)
        total_tokens += ntokens
        tokens += ntokens
        if i % 40 == 1 and (mode == "train" or mode == "train+log"):
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            print(
                (
                    "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f "
                    + "| Tokens / Sec: %7.1f | Learning Rate: %6.1e"
                )
                % (i, n_accum, float(loss) / ntokens, tokens / elapsed, lr)
            )
            start = time.time()
            tokens = 0
        del loss
        del loss_node
    if (mode == "train" or mode == "train+log") and window_tokens:
        _step_on_token_mean(model, optimizer, scheduler, window_tokens)
        n_accum += 1
        train_state.accum_step += 1
    return total_loss / total_tokens, train_state


def _step_on_token_mean(model, optimizer, scheduler, window_tokens):
    """Divide summed gradients by the window's token count, then update.

    Each backward added a sum of token losses. Dividing by the non-pad
    tokens in the window makes the step a mean over those tokens, so a
    short batch and a long batch are weighted by length.
    """
    if window_tokens:
        scale = 1.0 / window_tokens
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)
        optimizer.step()
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
