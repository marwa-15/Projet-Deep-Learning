import torch
import torch.nn as nn

def cross_correlation_2d(X, K):
    """
    Calcule la corrélation croisée 2D entre une entrée X (tenseur 2D) et un noyau K (tenseur 2D).
    """
    h, w = K.shape
    out_h = X.shape[0] - h + 1
    out_w = X.shape[1] - w + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y

def max_pooling_2d(X, pool_size=(2, 2), stride=2):
    """
    Calcule le Max-Pooling 2D sur une entrée X (tenseur 2D).
    """
    ph, pw = pool_size
    out_h = (X.shape[0] - ph) // stride + 1
    out_w = (X.shape[1] - pw) // stride + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r_start = i * stride
            c_start = j * stride
            Y[i, j] = X[r_start:r_start + ph, c_start:c_start + pw].max()
    return Y

def avg_pooling_2d(X, pool_size=(2, 2), stride=2):
    """
    Calcule l'Average-Pooling 2D sur une entrée X (tenseur 2D).
    """
    ph, pw = pool_size
    out_h = (X.shape[0] - ph) // stride + 1
    out_w = (X.shape[1] - pw) // stride + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            r_start = i * stride
            c_start = j * stride
            Y[i, j] = X[r_start:r_start + ph, c_start:c_start + pw].mean()
    return Y

def compare_with_pytorch():
    """
    Compare les implémentations manuelles avec les modules PyTorch correspondants.
    """
    print("\n=== Validation des Implémentations Manuelles vs PyTorch ===")
    
    # Fixer la graine aléatoire pour la reproductibilité
    torch.manual_seed(42)
    
    # 1. Comparaison de la corrélation croisée 2D
    X = torch.rand(6, 6)
    K = torch.rand(3, 3)
    Y_custom = cross_correlation_2d(X, K)
    
    conv = nn.Conv2d(1, 1, kernel_size=3, bias=False)
    # PyTorch attend les poids sous la forme (out_channels, in_channels, kernel_height, kernel_width)
    conv.weight.data = K.view(1, 1, 3, 3)
    
    X_pt = X.view(1, 1, 6, 6)
    with torch.no_grad():
        Y_pt = conv(X_pt)
    Y_pt_squeezed = Y_pt.squeeze()
    
    diff_conv = torch.abs(Y_custom - Y_pt_squeezed).max().item()
    print(f"Convolution/Corrélation 2D - Différence maximale : {diff_conv:.8e}")
    
    # 2. Comparaison du Max Pooling
    X_pool = torch.rand(8, 8)
    Y_mp_custom = max_pooling_2d(X_pool, pool_size=(2, 2), stride=2)
    
    mp = nn.MaxPool2d(kernel_size=2, stride=2)
    with torch.no_grad():
        Y_mp_pt = mp(X_pool.view(1, 1, 8, 8))
    Y_mp_pt_squeezed = Y_mp_pt.squeeze()
    
    diff_mp = torch.abs(Y_mp_custom - Y_mp_pt_squeezed).max().item()
    print(f"Max Pooling 2D - Différence maximale : {diff_mp:.8e}")
    
    # 3. Comparaison de l'Average Pooling
    Y_ap_custom = avg_pooling_2d(X_pool, pool_size=(2, 2), stride=2)
    
    ap = nn.AvgPool2d(kernel_size=2, stride=2)
    with torch.no_grad():
        Y_ap_pt = ap(X_pool.view(1, 1, 8, 8))
    Y_ap_pt_squeezed = Y_ap_pt.squeeze()
    
    diff_ap = torch.abs(Y_ap_custom - Y_ap_pt_squeezed).max().item()
    print(f"Average Pooling 2D - Différence maximale : {diff_ap:.8e}")
    
    success = diff_conv < 1e-6 and diff_mp < 1e-6 and diff_ap < 1e-6
    if success:
        print("-> Toutes les implémentations manuelles sont validées avec succès (écart < 1e-6) !\n")
    else:
        print("-> Attention : Écart important constaté avec PyTorch.\n")
        
    return diff_conv, diff_mp, diff_ap

if __name__ == "__main__":
    compare_with_pytorch()
