import sys

def verify(device=0):
    if sys.version_info[:2] != (3,12):
        raise RuntimeError("请使用 Python 3.12")
    import torch
    import torchvision
    if not torch.cuda.is_available() or not torch.version.cuda or tuple(map(int,torch.version.cuda.split('.')[:2])) < (12,8):
        raise RuntimeError(f"CUDA 不可用或低于 12.8，torch={torch.__version__} CUDA={torch.version.cuda}。见 README")
    torch.cuda.set_device(device)
    with torch.inference_mode():
        a=torch.ones((16,16),device='cuda')
        if (a @ a).sum().item()!=4096:
            raise RuntimeError("CUDA matmul 失败")
        torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]],device='cuda'),a[0,:1],0.5)
        torch.cuda.synchronize()
    print("CUDA OK",torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),torch.cuda.get_device_capability())
if __name__=="__main__":
    verify()
