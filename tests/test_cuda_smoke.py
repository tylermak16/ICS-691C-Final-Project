import platform

import torch


def test_cuda_matmul_and_autograd():
    assert torch.cuda.is_available(), (
        f"CUDA is required for this smoke test. "
        f"PyTorch {torch.__version__}, build CUDA {torch.version.cuda}."
    )
    device = torch.device("cuda:0")
    inputs = torch.tensor([[1.0, 2.0]], device=device, requires_grad=True)
    weights = torch.tensor([[3.0], [4.0]], device=device, requires_grad=True)

    product = inputs @ weights
    squared_sum = product.square().sum()
    squared_sum.backward()
    torch.cuda.synchronize(device)

    assert squared_sum.is_cuda
    torch.testing.assert_close(squared_sum, torch.tensor(121.0, device=device))
    torch.testing.assert_close(inputs.grad, torch.tensor([[66.0, 88.0]], device=device))
    torch.testing.assert_close(weights.grad, torch.tensor([[22.0], [44.0]], device=device))

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    print(
        f"{torch.cuda.get_device_name(device)} | "
        f"compute capability {'.'.join(map(str, torch.cuda.get_device_capability(device)))} | "
        f"VRAM {free_bytes / 2**30:.2f}/{total_bytes / 2**30:.2f} GiB free"
    )
