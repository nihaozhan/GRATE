import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import get_laplacian, to_scipy_sparse_matrix
from torch_scatter import scatter

class GatedGCNConv(MessagePassing):
    def __init__(self, in_dim, out_dim, dim_emb=16, equivstable_pe=False):
        super(GatedGCNConv, self).__init__()
        self.A = nn.Linear(in_dim, out_dim, bias=True)
        self.B = nn.Linear(in_dim, out_dim, bias=True)
        self.D = nn.Linear(in_dim, out_dim, bias=True)
        self.E = nn.Linear(in_dim, out_dim, bias=True)
        self.EquivStablePE = equivstable_pe
        if self.EquivStablePE:
            self.pe_EquivStableLapPE = EquivStableLapPENodeEncoder(dim_emb=dim_emb)
            self.mlp_r_ij = nn.Sequential(nn.Linear(1, out_dim), nn.ReLU(inplace=True), 
                                          nn.Linear(out_dim, 1), nn.Sigmoid())

    def forward(self, x, edge_index):
        Ax = self.A(x)
        Bx = self.B(x)
        Dx = self.D(x)
        Ex = self.E(x)
        pe_LapPE = self.pe_EquivStableLapPE(x, edge_index) if self.EquivStablePE else None
        x = self.propagate(edge_index, Bx=Bx, Dx=Dx, Ex=Ex, Ax=Ax, PE=pe_LapPE)
        
        return x

    def message(self, Dx_i, Ex_j, PE_i, PE_j):
        e_ij = Dx_i + Ex_j
        sigma_ij = torch.sigmoid(e_ij)
        if self.EquivStablePE:
            r_ij = ((PE_i - PE_j) ** 2).sum(dim=-1, keepdim=True)
            r_ij = self.mlp_r_ij(r_ij)  # the MLP is 1 dim --> hidden_dim --> 1 dim
            sigma_ij = sigma_ij * r_ij
        
        return sigma_ij

    def aggregate(self, sigma_ij, index, Bx_j, Bx):
        dim_size = Bx.shape[0]  # or None ??   <--- Double check this
        sum_sigma_x = sigma_ij * Bx_j
        numerator_eta_xj = scatter(sum_sigma_x, index, 0, None, dim_size, reduce='sum')
        sum_sigma = sigma_ij
        denominator_eta_xj = scatter(sum_sigma, index, 0, None, dim_size, reduce='sum')
        out = numerator_eta_xj / (denominator_eta_xj + 1e-6)
        
        return out

    def update(self, aggr_out, Ax):
        x = Ax + aggr_out
        
        return x

class EquivStableLapPENodeEncoder(nn.Module):
    def __init__(self, dim_emb):
        super(EquivStableLapPENodeEncoder, self).__init__()

        self.linear_encoder_eigenvec = nn.Linear(10, dim_emb)

    def forward(self, x, edge_index):
        device = x.device
        L = to_scipy_sparse_matrix(*get_laplacian(edge_index, normalization='sym', num_nodes=x.size()[0]))
        evals, evects = np.linalg.eigh(L.toarray())
        evals = torch.from_numpy(np.real(evals)).to(device)
        evects = torch.from_numpy(np.real(evects)).to(device)
        EigVals, EigVecs = self.get_lap_decomp_stats(evals=evals, evects=evects, max_freqs=10, eigvec_norm='L2')
        empty_mask = torch.isnan(EigVecs)
        EigVecs[empty_mask] = 0.
        EigVecs = self.linear_encoder_eigenvec(EigVecs)

        return EigVecs
    
    def get_lap_decomp_stats(self, evals, evects, max_freqs, eigvec_norm='L2'):
        N = len(evals)  # Number of nodes, including disconnected nodes.
        # Keep up to the maximum desired number of frequencies.
        _, idx = torch.sort(evals)
        idx = idx[:max_freqs]
        evals, evects = evals[idx], evects[:, idx]
        evals = evals.clamp_min(0)
        # Normalize and pad eigen vectors.
        evects = evects.float()
        evects = self.eigvec_normalizer(evects, evals, normalization=eigvec_norm)
        if N < max_freqs:
            EigVecs = F.pad(evects, (0, max_freqs - N), value=float('nan'))
        else:
            EigVecs = evects
        # Pad and save eigenvalues.
        if N < max_freqs:
            EigVals = F.pad(evals, (0, max_freqs - N), value=float('nan')).unsqueeze(0)
        else:
            EigVals = evals.unsqueeze(0)
        EigVals = EigVals.repeat(N, 1).unsqueeze(2)

        return EigVals, EigVecs

    def eigvec_normalizer(self, EigVecs, EigVals, normalization="L2", eps=1e-12):
        # Implement different eigenvector normalizations.
        EigVals = EigVals.unsqueeze(0)

        if normalization == "L1":
            # L1 normalization: eigvec / sum(abs(eigvec))
            denom = EigVecs.norm(p=1, dim=0, keepdim=True)

        elif normalization == "L2":
            # L2 normalization: eigvec / sqrt(sum(eigvec^2))
            denom = EigVecs.norm(p=2, dim=0, keepdim=True)

        elif normalization == "abs-max":
            # AbsMax normalization: eigvec / max|eigvec|
            denom = torch.max(EigVecs.abs(), dim=0, keepdim=True).values

        elif normalization == "wavelength":
            # AbsMax normalization, followed by wavelength multiplication:
            # eigvec * pi / (2 * max|eigvec| * sqrt(eigval))
            denom = torch.max(EigVecs.abs(), dim=0, keepdim=True).values
            eigval_denom = torch.sqrt(EigVals)
            eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
            denom = denom * eigval_denom * 2 / np.pi

        elif normalization == "wavelength-asin":
            # AbsMax normalization, followed by arcsin and wavelength multiplication:
            # arcsin(eigvec / max|eigvec|)  /  sqrt(eigval)
            denom_temp = torch.max(EigVecs.abs(), dim=0, keepdim=True).values.clamp_min(eps).expand_as(EigVecs)
            EigVecs = torch.asin(EigVecs / denom_temp)
            eigval_denom = torch.sqrt(EigVals)
            eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
            denom = eigval_denom

        elif normalization == "wavelength-soft":
            # AbsSoftmax normalization, followed by wavelength multiplication:
            # eigvec / (softmax|eigvec| * sqrt(eigval))
            denom = (F.softmax(EigVecs.abs(), dim=0) * EigVecs.abs()).sum(dim=0, keepdim=True)
            eigval_denom = torch.sqrt(EigVals)
            eigval_denom[EigVals < eps] = 1  # Problem with eigval = 0
            denom = denom * eigval_denom

        else:
            raise ValueError(f"Unsupported normalization `{normalization}`")

        denom = denom.clamp_min(eps).expand_as(EigVecs)
        EigVecs = EigVecs / denom

        return EigVecs