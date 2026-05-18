import torch


def loss_function(model, x, y, noise, std):
    y_pred = model.forward(x)
    log_likeli = -torch.sum((y - y_pred) ** 2 / 2 / noise ** 2)
    log_prior = 0
    for p in model.parameters():
        log_prior += -torch.sum(p ** 2 / 2 / std ** 2)
    return -log_likeli - log_prior


def flatten(var_list):
    shapes = []
    vs = []
    n = var_list[0].shape[0]
    for v in var_list:
        shapes += [v.shape]
        vs += [v.reshape([n, -1])]
    vs = torch.concat(vs, dim=1)
    return vs, shapes


def unflatten(vs, shapes):
    var_list = []
    idx = 0
    for shape in shapes:
        length = shape[1] * shape[2]
        var_list += [vs[:, idx:idx+length].reshape(shape)]
        idx += length
    return var_list