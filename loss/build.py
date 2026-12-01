from loss.label_smoothing import LabelSmoothing


class SimpleLossCompute:
    "A simple loss compute and train function."

    def __init__(self, generator, criterion):
        self.generator = generator
        self.criterion = criterion

    def __call__(self, x, y):
        x = self.generator(x)
        # Sum, not mean. The training step divides by the window's token
        # count, so a short batch and a long batch are weighted by length.
        loss_sum = self.criterion(
            x.contiguous().view(-1, x.size(-1)),
            y.contiguous().view(-1),
        )
        return loss_sum.detach(), loss_sum


def _label_smoothing(vocab_tgt, config):
    return LabelSmoothing(
        size=len(vocab_tgt),
        padding_idx=vocab_tgt["<blank>"],
        smoothing=config["smoothing"],
    )


_CRITERIA = {
    "label_smoothing": _label_smoothing,
}


def build_loss(model, vocab_tgt, config, device):
    name = config["loss"]
    try:
        build_criterion = _CRITERIA[name]
    except KeyError:
        known = ", ".join(sorted(_CRITERIA))
        raise ValueError("Unknown loss %r. Known losses: %s" % (name, known)) from None
    criterion = build_criterion(vocab_tgt, config)
    criterion.to(device)
    return SimpleLossCompute(model.generator, criterion)
